# Qwen4 layer-major prefill (design + verify kit, NOT implemented)

Fork of JakeATX/llamAmpere, pinned to upstream tag **v0.8.2.2** (commit 3cd81237d9b6f762f9639137d80589cd244ad566).
Nothing here is upstream. Code is unchanged from v0.8.2.2; this branch adds only this note and two scripts.

## Idea (from Cirius0310/qwen-engine-llama.cpp, commit 2cc17c48, MIT)
Run a long prompt layer by layer across a group of ubatches (layer il for every ubatch, then il+1), so each host-resident
expert layer is uploaded to the GPU once per group instead of once per ubatch. Math and per-layer KV/state write order are
unchanged, so output should match the ubatch-major order bit for bit or within rounding. Source is a self-reported 643 -> 2204
tok/s prefill on a 4080 at 32K tokens; unmeasured here.

## What v0.8.2.2 already has
- INKB1 (`LLAMA_INK_B1=1`, `-b 16384`): layer-major prompt, but only for looped Inkling 2 Mini on hybrid iSWA memory
  (`ink_b1_prepare` returns "not a looped model" otherwise; `model.ink_b1_carry_rows()` is 0 for qwen4exp).
- INKSTREAM already streams Qwen4 host experts through two VRAM slots per prompt ubatch, so for Qwen4 the cost is one
  full expert sweep per ubatch. Layer-major would cut that to one sweep per group.

## Why this is not a patch yet
Not written, deliberately. qwen4exp uses `llama_memory_hybrid_idx` (QSA k-pool, recurrent state), not the iSWA memory INKB1
is written for, and INKB1 touches about 1,000 lines across llama-context, llama-graph, memory-hybrid and ink-stream.
The authoring box has 1 CPU, 1 GB RAM and no CUDA, so none of it could be compiled or run. A blind patch to a 20k-line
file that cannot be checked is worse than none. Needed work: (1) a `ink_b1_carry_rows` equivalent for qwen4exp, (2) group
apply/save for `llama_memory_hybrid_idx` including the k-pool and recurrent state, (3) MTP/drafter excluded as INKB1 does.

## Verify kit (run on the 3080 10GB, 12 GB card file `Qwen4-35B-A3B-ATX-10GB-3.1bpw.gguf`)
`scripts/verify-qwen4-layer-major.sh` does two things, and works today as a baseline (before any patch exists):
1. Lossless check: `llama-perplexity` saves base logits with the reference order, then recomputes with the candidate order
   and prints mean KLD, max |dp|, same-top-p. Pass bar: KLD and top-1 flips at rounding noise (same bar as the source
   post). With both runs on today's build the result must be ~0: that proves the harness itself is sound.
2. Speed and sweeps: `llama-server` prompt of ~32K tokens, reports prefill tok/s and the `[INKSTREAM]` GiB streamed line.
   The candidate should show fewer GiB streamed and higher prefill, decode unchanged.
Set `CAND_ENV` to the flag of the future implementation (planned name `LLAMA_LAYER_MAJOR=1`).

## Watch log
### 2026-12-11
- Upstream released **v0.8.2.3** (Dec 10): fixes the #171 server crash, caps per-message checkpoints (the RAM bloat and
  slower prompt reading in #168), plus Windows/host-memory fixes from #180. Aqas's A/B on his 3080 12 GB: 63K prompt
  3705 tok/s stock, 4346 tok/s with `LLAMA_CKPT_MSG=0`. No INKB1 extension to qwen4exp; the llama-context.cpp changes
  are checkpoint-ring (GH171) and image-projector reclaim (VISROT) only. The v0.8.2 prefill/RAM regression Ash was
  told to avoid is addressed here, so if this port proceeds, re-pin the branch to v0.8.2.3 rather than v0.8.2.2.
- Cirius0310 added **d2601518** (Dec 9): fixes NaN logits in the hot-expert refill path when a graph's last layer
  overlaps the lent memory (7/42 prompts bad before, 0/42 after). This is in his moe-cache, not the layer-major
  scheduler itself, but a port that keeps host-expert lending must carry an equivalent guard: do not refill expert
  banks that the running graph overlaps or looks up; rebuild that graph without the cache instead.
