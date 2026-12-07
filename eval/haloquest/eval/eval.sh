#!/usr/bin/env bash
# HaloQuest evaluation with a Gemini judge.
#
# Usage:
#   export GOOGLE_API_KEY=...            # your Google AI Studio API key
#   bash eval.sh                         # evaluates the default response file below
#   bash eval.sh ../answers/qwen25vl_7b_finer.jsonl
#
# Change RESP (or pass it as the first argument) to any response file inside ../answers
# to compute the accuracy.
set -euo pipefail

cd "$(dirname "$0")"

: "${GOOGLE_API_KEY:?Please set GOOGLE_API_KEY (export GOOGLE_API_KEY=...)}"

RESP="${1:-../answers/internvl35_8b_finer.jsonl}"
OUT_DIR="../results"
OUT="${OUT_DIR}/$(basename "${RESP}" .jsonl)_eval.jsonl"

mkdir -p "${OUT_DIR}"

python3 eval_haloquest.py \
  --question-file ../haloquest-eval.jsonl \
  --result-file "${RESP}" \
  --evaluation-result-file "${OUT}" \
  2>&1 | tee "${OUT%.jsonl}.log"
