# Drohne AI Lab — vLLM DFlash2 / XPU runtime checkpoint

Reproducibility notes for the Drohne AI Lab's DFlash2 speculative-decoding
integration on Intel XPU. This document describes the state captured by this
checkpoint commit — nothing more.

## 1. Base

- Upstream: `vllm-project/vllm` (`https://github.com/vllm-project/vllm.git`).
- Fork point: `3b829cf176aa4ef357b7edd61eb9352419a8adbd` on upstream `main`.
- On top of the fork point, 12 commits integrate DFlash2 speculative decoding
  (PR #52816, "local convolution + candidate selector") and a series of
  correctness/compatibility fixes, ending at `df2e6d621354c57f03b44d5347022f1c1f73aade`.
- This checkpoint commit adds the Intel XPU-specific runtime hardening and
  memory optimizations on top of that, as a single squashed working-tree
  snapshot (see §4 for what is and isn't included).
- Branch: `dflash2-xpu-shareable-checkpoint`.

The goal of the modifications is to run DFlash2 speculative decoding on a
single Intel Arc Pro XPU without the memory and graph-capture failures the
stock DFlash2 integration hits on that backend.

## 2. Hardware tested

- Intel Arc Pro B70, 30.3 GiB, single device.
- Not tested: multi-GPU / tensor-parallel XPU, other Intel GPU SKUs.

## 3. Software (captured from the running validated container)

```
OS:      Ubuntu 24.04.4 LTS
Python:  3.12.3
pip:     26.2.1
torch:   2.13.0+xpu (native XPU backend; intel_extension_for_pytorch is
         NOT installed and not required — do not add it)
vllm:    this checkpoint (editable install; `vllm.__version__` reads "dev"
         because the checkout has no packaged _version.py)
Base container image: vllm/vllm-openai-xpu
  (digest sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f)
```

Versions above were read from the container currently serving requests on
this validated configuration (image tag `mem-opt-002-final`, built from an
earlier point on this same branch). They were not changed for this ticket.

## 4. What this checkpoint includes

All changes are Intel-XPU-specific or required for DFlash2 to run correctly
on XPU. Nothing here changes CUDA/ROCm code paths.

- **DFlash2 core integration** (already committed history, `f5fbc247d2`..`df2e6d6213`):
  local-convolution + candidate-selector drafting, proposal-distribution
  contract, compile-cache namespacing. Not modified by this checkpoint.
- **Shared LM head, cross-dtype safe** (`qwen3_dflash.py`, `qwen3_dflash2.py`):
  the draft model reuses the target's LM head storage instead of holding an
  independent copy, with explicit dtype casts at every boundary where the
  draft's hidden-state dtype and the (possibly quantized) head's weight
  dtype can differ.
- **XPU Graph capture hardening** (`spec_decode/dflash/speculator.py`):
  the DFlash2 forward pass is excluded from CUDAGraphMode.FULL capture.
  On XPU, the previous behavior grew a graph-private allocator reservation
  the size of the LM head every capture; this returns capture-time graph
  memory from ~2.85 GiB to ~0.48 GiB with a ~2% steady-state throughput
  cost. Target model graphs (PIECEWISE/FULL) are unaffected.
- **XPU FP8 block-scaled GEMM kernel fix** (`kernels/linear/scaled_mm/xpu.py`):
  Inductor's XPU Triton lowering cannot compile clamp/cast arithmetic
  directly in `float8_e4m3fn`; activation quantization is kept as an opaque
  XPU custom op instead.
- **Draft model config resolution fixes** (`qwen3_dflash.py`,
  `spec_decode/dflash/utils.py`): the draft model previously read
  `get_num_layers` / `get_vocab_size` and built its non-causal-layer
  detection from the *target's* `vllm_config.model_config` instead of
  `speculative_config.{target_model_config,draft_model_config}`. This is a
  correctness fix, not an optimization — with a target/draft pair that
  differ in layer count or vocab size it silently used the wrong model's
  values.
- **Selective draft quantization** (`config/speculative.py`,
  `model_executor/models/utils.py`, and the QKV de-fusion in
  `qwen3_dflash.py`): `VLLM_DFLASH2_DRAFT_BF16=1` forces the draft model to
  load in BF16 regardless of the target's dtype (this is the currently
  validated, currently-serving configuration). `VLLM_DFLASH2_FP8_EXCLUDE`
  additionally allows quantizing only some of the draft's linear layers to
  FP8 (comma-separated group names: `attention`, `mlp`, `fc`, `q`, `k`,
  `v`, `o`) while keeping the rest BF16; this requires the q/k/v projections
  to be de-fused (no longer a single fused `qkv_proj`) so each can be
  independently quantized. **See §7 — this path is not validated by this
  checkpoint.**
- **KV-cache group-size padding fix** (`v1/core/kv_cache_utils.py`): the
  min/max layer-bucket heuristic for grouping KV-cache pages can over-pad
  when one bucket (e.g. a short speculative-draft layer set) is a small
  outlier next to much larger target-model buckets. This searches
  divisor-based candidate group sizes and uses one only if it strictly
  reduces total padding; a no-op for the common case. Independent of the
  FP8 question above — no model-math or quality impact, memory/scheduling
  only.
- **Capture-memory logging** (`v1/worker/gpu/model_runner.py`): `logger.info`
  calls reporting free/allocated/reserved XPU memory before and after
  target and DFlash2 graph capture. Diagnostic only, no behavior change.

## 5. What was deliberately left out of this checkpoint

- A `vllm/v1/core/sched/scheduler.py` working-tree change was **not**
  committed. It is an explicitly self-labeled "diagnostic prototype" for a
  different, unrelated investigation (long-context prefill scheduling
  budget, ticket VLLM-QWEN38-LONGCTX-PREFILL-008), gated behind
  `VLLM_DIAG_PREFILL_MAX_BATCHED_TOKENS` and inert unless that variable is
  set. It remains in the working tree, uncommitted.
- Ticket-numbered `Dockerfile.shared-head-*` build files, internal
  `VLLM-DFLASH2-MEM-OPT-*` evidence-dossier markdown files, and a one-off
  `tools/opt002_bench.py` benchmark script were left untracked. They're
  internal lab research artifacts (this document distills the parts of
  them relevant to reproducing the runtime); they are not deleted, just
  not part of this commit.
- `__pycache__/` directories (already covered by the repo's existing
  `.gitignore`).

## 6. Installing from a clean clone

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
git fetch <this-repo-remote> dflash2-xpu-shareable-checkpoint
git checkout dflash2-xpu-shareable-checkpoint

# vLLM's own XPU build/install path (see docs/getting_started/installation/xpu.md
# in this checkout for the current upstream instructions); this checkpoint
# does not change build requirements. As validated here, using the project's
# published XPU container as a base:
#   FROM vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f
# then an editable install of this checkout on top.
```

## 7. Running DFlash2 on XPU

```bash
export VLLM_XPU_ENABLE_XPU_GRAPH=1      # required: XPU Graph is off by default upstream
export VLLM_DFLASH2_DRAFT_BF16=1        # validated: keep the draft model in BF16

vllm serve /path/to/target-model \
  --quantization gptq \
  --dtype half \
  --max-model-len <max-context-tokens> \
  --gpu-memory-utilization 0.97 \
  --kv-cache-dtype fp8 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --no-enable-prefix-caching \
  --served-model-name <name> \
  --speculative-config '{"method":"dflash","model":"/path/to/draft-model","num_speculative_tokens":7}'
```

The flags above (target quantization, `--kv-cache-dtype fp8`, `N=7`
speculative tokens, `--max-num-seqs 1`) match the configuration currently
validated and serving on this branch's `mem-opt-002-final` build. They are
this lab's operating point, not a requirement of the code — adjust
quantization/context/concurrency for your own target model and hardware.

`VLLM_DFLASH2_FP8_EXCLUDE` is present in the code but **not set** in the
validated configuration above; see §7.1.

### 7.1 Open question: draft-model FP8 quantization

Earlier experiments on this branch (recorded locally as
`VLLM-DFLASH2-MEM-OPT-003` / `-004`, not included in this commit) fully
FP8-quantized the draft model's linear layers and found it measurably
**regresses speculative-decoding acceptance rate** (~32% → ~29-31% across
several configurations), and was rejected as an operating point for that
reason. `VLLM_DFLASH2_FP8_EXCLUDE` (§4) is a later, more targeted attempt —
quantize only some projections, not all — meant to recover some of the
memory saving without the acceptance regression. **This checkpoint does not
include an equivalent acceptance-rate evidence dossier for the selective-FP8
path.** Treat it as experimental and unvalidated until one exists; the
validated, currently-serving configuration is plain BF16 draft
(`VLLM_DFLASH2_DRAFT_BF16=1`, `VLLM_DFLASH2_FP8_EXCLUDE` unset).

## 8. Follow-ups (not implemented by this checkpoint)

- Produce an acceptance-rate / memory A/B dossier for
  `VLLM_DFLASH2_FP8_EXCLUDE` before recommending it as a serving
  configuration (§7.1).
- The live-serving container (`mem-opt-002-final`) predates the KV-cache
  group-padding fix (§4) and the selective-FP8 plumbing; it has not been
  rebuilt against this checkpoint. Rebuilding and re-validating against the
  existing acceptance/memory dossiers before switching production traffic
  is outside the scope of this checkpoint.
