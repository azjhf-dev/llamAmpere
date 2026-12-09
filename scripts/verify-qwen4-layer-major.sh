#!/usr/bin/env bash
# Usage: MODEL=/path/Qwen4-35B-A3B-ATX-10GB-3.1bpw.gguf PPL=/path/wiki.test.raw BUILD=build-sm86 \
#        [CAND_ENV='LLAMA_LAYER_MAJOR=1'] [REF_ENV='LLAMA_LAYER_MAJOR=0'] scripts/verify-qwen4-layer-major.sh
# Reference and candidate run the same binary and args; only the env differs. Not run by its author (no GPU).
set -euo pipefail
: "${MODEL:?}"; : "${PPL:?}"; BUILD=${BUILD:-build-sm86}
REF_ENV=${REF_ENV:-LLAMA_LAYER_MAJOR=0}; CAND_ENV=${CAND_ENV:-LLAMA_LAYER_MAJOR=1}
ARGS=(-m "$MODEL" -f "$PPL" -c 32768 -b 16384 -ub 512 -fa on --cpu-moe --moe-cache auto --chunks 4)
OUT=${OUT:-verify-out}; mkdir -p "$OUT"; LOGITS="$OUT/base.kld"
echo "== reference ($REF_ENV): save logits"
env "$REF_ENV" "$BUILD/bin/llama-perplexity" "${ARGS[@]}" --kl-divergence-base "$LOGITS" 2>&1 | tee "$OUT/ref.log" | tail -n 5
echo "== candidate ($CAND_ENV): KLD against reference"
env "$CAND_ENV" "$BUILD/bin/llama-perplexity" "${ARGS[@]}" --kl-divergence-base "$LOGITS" --kl-divergence 2>&1 | tee "$OUT/cand.log" | grep -E "Mean +KLD|Maximum KLD|Same top p|Mean +Δp|Maximum Δp|Final estimate" || true
echo "== sweeps and speed: look for [INKSTREAM] GiB streamed and the prompt eval tok/s in each log"
for E in "$REF_ENV" "$CAND_ENV"; do
  echo "-- $E"; env "$E" "$BUILD/bin/llama-cli" -m "$MODEL" -f "$PPL" -c 32768 -b 16384 -ub 512 -fa on --cpu-moe --moe-cache auto -n 64 -no-cnv 2>&1 | grep -E "INKSTREAM|prompt eval|eval time" | tail -n 6
done
echo "Pass: mean KLD ~0 and Same top p ~100% (rounding noise), fewer GiB streamed, higher prefill tok/s, decode unchanged."
