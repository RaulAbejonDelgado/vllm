# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the XPU GDN dispatch in ``vllm._xpu_ops``.

The fused ``gdn_attention`` op requires a homogeneous batch; its
``causal_conv1d`` stage rejects speculative and non-speculative tokens in the
same invocation. Continuous batching produces that mix, so mixed batches must
be split into homogeneous groups and run through the split ops instead.

The ops are stubbed, so these tests need no XPU device.
"""

import types
from unittest.mock import patch

import pytest
import torch

from vllm._xpu_ops import _gdn_attention_core_xpu_impl

NUM_K_HEADS = 4
NUM_V_HEADS = 8
HEAD_K_DIM = 16
HEAD_V_DIM = 16
TP_SIZE = 1


class _RecordingOps:
    """Stands in for ``torch.ops._xpu_C``, recording how each op is called."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def gdn_attention(self, *args, **kwargs):
        self.calls.append(("gdn_attention", kwargs))

    def causal_conv1d(self, group_z, group_qkvz, group_ba, *args, **kwargs):
        self.calls.append(("causal_conv1d", kwargs))
        num_tokens = group_z.size(0)
        group_z.fill_(float(num_tokens))
        empty = torch.zeros(num_tokens, 1)
        return [empty, empty, empty, empty, empty]

    def gated_delta_rule(self, group_out, *args, **kwargs):
        self.calls.append(("gated_delta_rule", kwargs))
        # Tag spec output 1.0 and non-spec output 2.0 so the merge is checkable.
        group_out.fill_(1.0 if kwargs["num_spec_decodes"] > 0 else 2.0)


def _make_layer():
    conv1d = types.SimpleNamespace(weight=torch.zeros(4, 1, 4), bias=None)
    return types.SimpleNamespace(
        prefix="layer",
        num_k_heads=NUM_K_HEADS,
        num_v_heads=NUM_V_HEADS,
        head_k_dim=HEAD_K_DIM,
        head_v_dim=HEAD_V_DIM,
        conv1d=conv1d,
        activation="silu",
        A_log=torch.zeros(NUM_V_HEADS),
        dt_bias=torch.zeros(NUM_V_HEADS),
        kv_cache=(torch.zeros(4, 4), torch.zeros(4, 4)),
        tp_size=TP_SIZE,
        gqa_interleaved_layout=False,
    )


def _make_metadata(
    *,
    num_actual_tokens: int,
    num_prefills: int,
    num_decodes: int,
    num_spec_decodes: int,
    spec_token_indx: torch.Tensor | None,
    non_spec_token_indx: torch.Tensor | None,
):
    spec = num_spec_decodes > 0
    non_spec = num_prefills + num_decodes > 0
    return types.SimpleNamespace(
        num_actual_tokens=num_actual_tokens,
        num_accepted_tokens=torch.ones(num_spec_decodes, dtype=torch.int32)
        if spec
        else None,
        num_prefills=num_prefills,
        num_decodes=num_decodes,
        num_spec_decodes=num_spec_decodes,
        has_initial_state=torch.zeros(num_prefills + num_decodes, dtype=torch.bool)
        if non_spec
        else None,
        non_spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32)
        if non_spec
        else None,
        non_spec_token_indx=non_spec_token_indx,
        non_spec_state_indices_tensor=torch.zeros(
            max(num_prefills + num_decodes, 1), dtype=torch.int32
        )
        if non_spec
        else None,
        spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32) if spec else None,
        spec_token_indx=spec_token_indx,
        spec_state_indices_tensor=torch.zeros(
            (max(num_spec_decodes, 1), 5), dtype=torch.int32
        )
        if spec
        else None,
        spec_sequence_masks=torch.ones(1, dtype=torch.bool) if spec else None,
    )


def _run(metadata, num_actual_tokens: int, ops: _RecordingOps):
    layer = _make_layer()
    core_attn_out = torch.zeros(num_actual_tokens, NUM_V_HEADS, HEAD_V_DIM)
    z = torch.zeros(num_actual_tokens, NUM_V_HEADS, HEAD_V_DIM)
    qkvz = torch.zeros(num_actual_tokens, 8)
    ba = torch.zeros(num_actual_tokens, 2 * NUM_V_HEADS)
    forward_context = types.SimpleNamespace(
        no_compile_layers={"layer": layer},
        attn_metadata={"layer": metadata},
    )

    with (
        patch("vllm.forward_context.get_forward_context", return_value=forward_context),
        patch(
            "vllm.v1.attention.backends.gdn_attn.GDNAttentionMetadata",
            types.SimpleNamespace,
        ),
        patch.object(torch.ops, "_xpu_C", ops, create=True),
    ):
        _gdn_attention_core_xpu_impl(core_attn_out, z, qkvz, ba, "layer")
    return core_attn_out, z


@pytest.mark.parametrize(
    "num_prefills,num_decodes,num_spec_decodes",
    [(1, 0, 0), (0, 2, 0), (0, 0, 1)],
)
def test_homogeneous_batch_uses_fused_op(
    num_prefills: int, num_decodes: int, num_spec_decodes: int
):
    """A homogeneous batch must still take the single fused op."""
    ops = _RecordingOps()
    num_tokens = 5 if num_spec_decodes else 4
    metadata = _make_metadata(
        num_actual_tokens=num_tokens,
        num_prefills=num_prefills,
        num_decodes=num_decodes,
        num_spec_decodes=num_spec_decodes,
        spec_token_indx=torch.arange(num_tokens, dtype=torch.int32)
        if num_spec_decodes
        else None,
        non_spec_token_indx=None,
    )
    _run(metadata, num_tokens, ops)

    assert [name for name, _ in ops.calls] == ["gdn_attention"]


def test_mixed_batch_splits_into_homogeneous_groups():
    """A mixed batch must avoid the fused op and run both groups separately."""
    ops = _RecordingOps()
    # One speculative sequence (5 tokens) alongside one prefill (7 tokens).
    spec_indx = torch.arange(0, 5, dtype=torch.int32)
    non_spec_indx = torch.arange(5, 12, dtype=torch.int32)
    metadata = _make_metadata(
        num_actual_tokens=12,
        num_prefills=1,
        num_decodes=0,
        num_spec_decodes=1,
        spec_token_indx=spec_indx,
        non_spec_token_indx=non_spec_indx,
    )
    core_attn_out, z = _run(metadata, 12, ops)

    names = [name for name, _ in ops.calls]
    assert "gdn_attention" not in names
    assert names.count("causal_conv1d") == 2
    assert names.count("gated_delta_rule") == 2

    # Every op invocation must itself be homogeneous.
    for name, kwargs in ops.calls:
        spec = kwargs["num_spec_decodes"] > 0
        non_spec = kwargs["num_prefills"] + kwargs["num_decodes"] > 0
        assert not (spec and non_spec), f"{name} received a mixed batch"

    group_sizes = sorted(
        kwargs["num_actual_tokens"]
        for name, kwargs in ops.calls
        if name == "causal_conv1d"
    )
    assert group_sizes == [5, 7]

    # Outputs land at the original token positions of each group.
    assert torch.all(core_attn_out[spec_indx.long()] == 1.0)
    assert torch.all(core_attn_out[non_spec_indx.long()] == 2.0)
    assert torch.all(z[spec_indx.long()] == 5.0)
    assert torch.all(z[non_spec_indx.long()] == 7.0)


def test_mixed_batch_with_scattered_indices():
    """Group indices are interleaved, not contiguous slices of the batch."""
    ops = _RecordingOps()
    spec_indx = torch.tensor([1, 3, 5, 7, 9], dtype=torch.int32)
    non_spec_indx = torch.tensor([0, 2, 4, 6, 8], dtype=torch.int32)
    metadata = _make_metadata(
        num_actual_tokens=10,
        num_prefills=2,
        num_decodes=0,
        num_spec_decodes=1,
        spec_token_indx=spec_indx,
        non_spec_token_indx=non_spec_indx,
    )
    core_attn_out, _ = _run(metadata, 10, ops)

    assert "gdn_attention" not in [name for name, _ in ops.calls]
    assert torch.all(core_attn_out[spec_indx.long()] == 1.0)
    assert torch.all(core_attn_out[non_spec_indx.long()] == 2.0)


def test_mixed_batch_with_single_token_groups():
    """Smallest valid mixed batch: one spec token and one non-spec token."""
    ops = _RecordingOps()
    metadata = _make_metadata(
        num_actual_tokens=2,
        num_prefills=0,
        num_decodes=1,
        num_spec_decodes=1,
        spec_token_indx=torch.tensor([1], dtype=torch.int32),
        non_spec_token_indx=torch.tensor([0], dtype=torch.int32),
    )
    core_attn_out, _ = _run(metadata, 2, ops)

    names = [name for name, _ in ops.calls]
    assert "gdn_attention" not in names
    assert names.count("causal_conv1d") == 2
    assert core_attn_out[1, 0, 0] == 1.0
    assert core_attn_out[0, 0, 0] == 2.0


def test_mixed_batch_runs_spec_group_before_non_spec():
    """Groups run in the order the fused op runs them internally: spec first.

    Keeping the split path in the same order preserves the fused op's execution
    semantics.
    """
    ops = _RecordingOps()
    spec_indx = torch.arange(0, 5, dtype=torch.int32)
    non_spec_indx = torch.arange(5, 12, dtype=torch.int32)
    metadata = _make_metadata(
        num_actual_tokens=12,
        num_prefills=1,
        num_decodes=0,
        num_spec_decodes=1,
        spec_token_indx=spec_indx,
        non_spec_token_indx=non_spec_indx,
    )
    core_attn_out, _ = _run(metadata, 12, ops)

    is_spec_call = [kwargs["num_spec_decodes"] > 0 for _, kwargs in ops.calls]
    assert is_spec_call == [True, True, False, False], (
        f"expected spec group first, got {is_spec_call}"
    )

    # Execution order must not affect where each group's output lands.
    assert torch.all(core_attn_out[spec_indx.long()] == 1.0)
    assert torch.all(core_attn_out[non_spec_indx.long()] == 2.0)


def test_mixed_groups_preserve_state_indices():
    """Each group passes its state indices through unchanged."""
    ops = _RecordingOps()
    metadata = _make_metadata(
        num_actual_tokens=12,
        num_prefills=1,
        num_decodes=0,
        num_spec_decodes=1,
        spec_token_indx=torch.arange(0, 5, dtype=torch.int32),
        non_spec_token_indx=torch.arange(5, 12, dtype=torch.int32),
    )
    metadata.spec_state_indices_tensor = torch.tensor(
        [[3, 3, 3, 3, 3]], dtype=torch.int32
    )
    metadata.non_spec_state_indices_tensor = torch.tensor([7], dtype=torch.int32)
    _run(metadata, 12, ops)

    for name, kwargs in ops.calls:
        if kwargs["num_spec_decodes"] > 0:
            assert kwargs["non_spec_state_indices_tensor"] is None
            # State indices address per-request cache slots, so they must reach
            # the op untouched; only token indices are compacted.
            assert torch.equal(
                kwargs["spec_state_indices_tensor"],
                metadata.spec_state_indices_tensor,
            )
        else:
            assert kwargs["spec_state_indices_tensor"] is None
            assert torch.equal(
                kwargs["non_spec_state_indices_tensor"],
                metadata.non_spec_state_indices_tensor,
            )
