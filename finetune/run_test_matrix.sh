#!/usr/bin/env bash
# Score each final configuration once on the CORD test split, through Ollama, like the service runs it.
# Run from the repository root after the chosen adapters are exported (finetune/export.py) and reviewed on dev.
# Every run checkpoints per receipt, so rerunning this script resumes instead of re-scoring.
#
#   FT_SMALL=docflow-receipts-0.5b FT_LARGE=docflow-receipts-1.5b bash finetune/run_test_matrix.sh
set -euo pipefail
PY=${PY:-.venv/Scripts/python.exe}
: "${FT_SMALL:?name of the exported fine-tuned 0.5B model}"
BASE_SMALL=${BASE_SMALL:-qwen2.5-0.5b-base-q8}

for ocr in gold rapidocr; do
  # The baselines again with the two changes chosen on validation: no repeat penalty, and no auto-approval of a total
  # that isn't printed in the text. The tag keeps the earlier published runs in their own files.
  "$PY" -m evals.run_eval --extractor rules --ocr "$ocr" --tag v2
  "$PY" -m evals.run_eval --extractor llm --ocr "$ocr" --tag v2
  "$PY" -m evals.run_eval --extractor cascade --ocr "$ocr" --tag v2
  # The same short prompt and reduced schema with three sets of weights: prompted 0.5B, fine-tuned, prompted 3B.
  DOCFLOW_FT_MODEL=$BASE_SMALL "$PY" -m evals.run_eval --extractor ft --ocr "$ocr"
  DOCFLOW_FT_MODEL=$FT_SMALL "$PY" -m evals.run_eval --extractor ft --ocr "$ocr"
  DOCFLOW_FT_MODEL=qwen2.5:3b "$PY" -m evals.run_eval --extractor ft --ocr "$ocr"
  if [ -n "${FT_LARGE:-}" ]; then
    DOCFLOW_FT_MODEL=$FT_LARGE "$PY" -m evals.run_eval --extractor ft --ocr "$ocr"
  fi
  # The product configuration: rules, then the fine-tuned model, then the 3B for what still fails validation.
  DOCFLOW_FT_MODEL=$FT_SMALL "$PY" -m evals.run_eval --extractor cascade-ft --ocr "$ocr"
done
"$PY" -m evals.run_eval --report
