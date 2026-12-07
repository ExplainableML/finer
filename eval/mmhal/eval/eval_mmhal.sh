#!/usr/bin/env bash
# MMHal-Bench evaluation with a GPT judge.
#
# Usage:
#   export OPENAI_API_KEY=...            # your OpenAI API key
#   bash eval_mmhal.sh                   # evaluates the default response file below
#   bash eval_mmhal.sh ../answers/responses_qwen25vl_7b_finer.json
#
# Change RESP (or pass it as the first argument) to any response file inside ../answers
# to compute the average score and hallucination rate.
set -euo pipefail

cd "$(dirname "$0")"

: "${OPENAI_API_KEY:?Please set OPENAI_API_KEY (export OPENAI_API_KEY=...)}"

RESP="${1:-../answers/responses_internvl8b_finer.json}"
MODEL="${MODEL:-gpt-4.1-mini}"
OUT_DIR="../results"
OUT="${OUT_DIR}/$(basename "${RESP}" .json)_${MODEL}.json"

mkdir -p "${OUT_DIR}"

python3 eval_mmhal.py \
  --response "${RESP}" \
  --evaluation "${OUT}" \
  --gpt-model "${MODEL}" \
  2>&1 | tee "${OUT%.json}.log"
