# Fine-tuning a small model for receipt extraction

The default LLM step in DocFlow is Qwen2.5-3B, prompted with the rules and a worked example. This folder trains a
much smaller model (Qwen2.5-0.5B or 1.5B, both Apache 2.0) on receipts with LoRA, serves it through Ollama like any
other model, and adds it to the cascade before the 3B: rules first, then the small model, and the 3B only for what
still doesn't reconcile.

## What the model learns

CORD v2 labels line items and amounts, not merchant, date or invoice number. So the fine-tuned model returns only
the labelled part (`ReceiptAmounts` in `docflow/extract/finetuned.py`), with a short prompt and no worked example,
and the header fields come from the rule extractor. Training on nulls for the header fields would have taught it
to ignore text that is printed. The header fields aren't scored by the eval, so for this model they are unmeasured.

Each receipt gives two training examples: the dataset's own OCR text, and RapidOCR text from the photo, which is
what the service sees in production. RapidOCR loses or misreads some labelled amounts (272 amounts in 142 of the 684
train photos it could read; 7 photos gave no text and were skipped). Two variants handle that differently. `keep` trains on the true amount anyway, so the model learns
to repair OCR. `null` blanks amounts that aren't in the text, so the model learns to copy only what it can see. The
choice between them is made on the validation split.

## Keeping the test split honest

CORD's splits share near-copies: 31 of the 100 test receipts and 33 of the 100 validation receipts have a match in
train (the same text, or the same items and total, or text similarity of 85 or more). `overlap.py` drops those 109
train receipts before training, which leaves 691 receipts and 1,375 examples. The results also report the 69 test receipts with no match in the original
train split. All choices (variant, epochs, model size) are made on validation. The test split is scored once per
final configuration, and it had already been used twice for the earlier results in the main README.

## Reproduce

Two environments: the DocFlow one for data and evaluation (it has RapidOCR), and a CUDA one for training.

```bash
# data (DocFlow environment)
python -m evals.prepare_cord --split train --images --out F:/mission-ml/data/cord
python -m finetune.overlap --train F:/mission-ml/data/cord/train --out F:/mission-ml/data/cord/train_excluded.json
python -m finetune.build_data --train-dir F:/mission-ml/data/cord/train --out F:/mission-ml/data/ft-keep --ocr-targets keep

# training (CUDA environment: torch, transformers, peft, accelerate; bitsandbytes for --qlora)
python finetune/train_lora.py --base Qwen/Qwen2.5-0.5B-Instruct --data F:/mission-ml/data/ft-keep --out F:/mission-ml/runs/r1
python -m finetune.score_preds F:/mission-ml/runs/r1/epoch*/val_preds.jsonl      # DocFlow environment

# serving
python finetune/export.py --base Qwen/Qwen2.5-0.5B-Instruct --adapter F:/mission-ml/runs/r1/epoch2 \
    --out F:/mission-ml/runs/r1/merged --name docflow-receipts-0.5b --quantize q8_0
DOCFLOW_FT_MODEL=docflow-receipts-0.5b python -m evals.run_eval --extractor cascade-ft --ocr rapidocr
```

`train_lora.py` checkpoints every 50 steps and resumes after a crash or kill. It computes the loss only on the
answer tokens, and only projects those positions onto the 152k-token vocabulary, which keeps a 0.5B LoRA run at
about 1.6 GB of GPU memory.

## Choosing the model (validation split only)

The selection rule was written down before the runs were scored: the highest totals accuracy on RapidOCR text,
provided no more receipts are auto-approved with a wrong total than the existing cascade (2 on gold text, 4 on
RapidOCR). Runs within 2 points count as tied. After two epochs had been scored we noticed the tie-break ignored
line items and would have picked between tied runs on a difference of three amounts, so it was changed to: highest
RapidOCR item F1, then fewest amounts not in the OCR text, then the earlier epoch. The final choice is the same under
either version of the rule.

| 0.5B, validation, RapidOCR text | Totals | Field F1 | Item F1 | Auto-approved | Auto-approved, wrong total |
|---|---:|---:|---:|---:|---:|
| `keep`, epoch 1 | 87% | 0.885 | 0.749 | 67% | 4 |
| `keep`, epoch 2 | 88% | 0.892 | 0.840 | 68% | 3 |
| `keep`, epoch 3 (chosen) | 91% | 0.914 | 0.831 | 67% | 3 |
| `null`, epoch 1 | 85% | 0.872 | 0.770 | 63% | 2 |
| `null`, epoch 2 | 86% | 0.892 | 0.830 | 67% | 2 |
| `null`, epoch 3 | 87% | 0.912 | 0.818 | 63% | 1 |
| rules, then the 3B on failure (current default) | 75% | 0.795 | 0.668 | 62% | 4 |

`keep` epoch 3 won under the rule, but against `null` epoch 3 the gap is 4 points with a 95% paired-bootstrap
interval of 0 to 9, so it is the rule's pick rather than a clear winner. The two variants differ the way you'd
expect. Of the 24 amounts `keep` returned that aren't in the RapidOCR text, 12 are the correct value (it repaired
an OCR error) and 12 are wrong. `null` returned 5 such amounts. Three wrong auto-approvals against one is too few to
call either variant safer.

The rule-based numbers above are flattering: the rules were tuned on this split. The fine-tuned models never saw
it, and none of their training receipts is a near-copy of a validation receipt.

The figures above are from generation during training (Hugging Face, bf16, greedy). Qwen's generation config also
applied a repetition penalty of 1.1 there, the same for all nine checkpoints. Two validation receipts (ids 29 and 49)
have no labelled total, so 98% is the ceiling there, and an auto-approval of either one is counted as wrong.

## Serving choices, all made on validation

The chosen adapter is merged into the base model in float32, saved in float16 and served by Ollama as Q8_0 (about
0.8 GB of GPU memory with a 4,096-token context; the 3B needs 2.2 GB). Three things changed between training and
serving, each decided on validation before the test was run:

- Repeat penalty off. Ollama's default of 1.1 cost the served model 2 points of totals on RapidOCR text: it kept
  leaving out a subtotal that equalled the total. Turning it off was tested on 22 validation receipts, then on all 100.
  The 3B and the cascade got the same setting, so the comparison stays fair.
- The JSON schema only on retry. Enforcing the schema made each answer 2 to 4 s slower. Without it, the median on
  dataset text dropped from 4.1 s to 0.7 s, and 3 of 100 answers per input came back as broken JSON. So the model is
  asked without the schema first, and again with it only when the answer isn't valid JSON with exactly the expected
  keys. The prompted base model and the 3B nearly always need the second request, and their latencies include it.
- A total must be printed in the text to be auto-approved. The `keep` model returned 24 amounts on validation that
  aren't in the RapidOCR text: 12 were correct repairs and 12 were wrong, and the arithmetic check passes both. Four
  versions of this rule were compared on validation (off, total only, all amounts, all amounts and item prices), and
  "total only" removed the same wrong approvals as the stricter ones at the smallest cost. It applies to every
  extractor.

Served through Ollama on validation, the chosen 0.5B got 89% of totals on RapidOCR text and 97% on dataset text, with
3 wrong auto-approvals on RapidOCR text, 2 of them on the receipts with no label.

One code change happened during the test run. The untrained 0.5B, asked again with the schema, wrote an item list that
never ended (receipt 7, 222 s, scored as a failure), because Ollama keeps generating past a full context. The retry
was given a cap of 4,096 tokens, which can only cut off an answer that could never have been complete. No fine-tuned
result existed yet, and the 7 receipts already scored were kept.

## Test results

Each setup ran once on the 100 CORD test receipts. The bootstrap intervals are 95% paired intervals over receipts.
Five test receipts have no labelled total.

| Test, RapidOCR text | Totals | Field F1 | Item F1 | Auto-approved | Wrong, labelled + no label | p50 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B, prompted, same prompt and schema | 39% | 0.324 | 0.259 | 0% | 0 | 7.5 s |
| Qwen2.5-3B, prompted, same prompt and schema | 61% | 0.648 | 0.469 | 36% | 0 + 1 | 8.9 s* |
| Qwen2.5-0.5B, fine-tuned (`keep`, epoch 3) | 85% | 0.898 | 0.787 | 67% | 1 + 1 | 0.7 s |
| Qwen2.5-1.5B, fine-tuned (QLoRA, epoch 1) | 86% | 0.879 | 0.732 | 62% | 1 + 2 | 1.5 s* |

\* Another program used the GPU during all or part of this run, so this latency may be too high.

| Test, dataset text | Totals | Field F1 | Item F1 | Auto-approved | Wrong, labelled + no label | p50 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B, prompted | 44% | 0.368 | 0.339 | 4% | 0 | 8.2 s |
| Qwen2.5-3B, prompted | 76% | 0.753 | 0.634 | 51% | 0 + 2 | 9.7 s |
| Qwen2.5-0.5B, fine-tuned | 95% | 0.963 | 0.920 | 82% | 0 + 3 | 0.8 s |
| Qwen2.5-1.5B, fine-tuned | 94% | 0.962 | 0.943 | 88% | 0 + 4 | 1.6 s |

Fine-tuning is worth 46 points of totals on RapidOCR text over the same model prompted (+36 to +56) and 24 over a
model six times its size (+15 to +33). On the 69 test receipts with no near-copy in the training data, the gain over
the 3B is the same (+23, from +13 to +33). The 3B does better with the main extractor's longer prompt (67% on
RapidOCR text), so the gap to the best 3B setup is 18 points, not 24. The 1.5B is no better than the 0.5B on totals (+1, -5 to +7) and twice as
slow, which matches what validation showed. The prompted 0.5B failed to produce usable JSON on 14 to 16 receipts even
with the schema, and the 1.5B's 62% of photo receipts auto-approved is lower than the 0.5B's 67%.

How these fit into DocFlow, and why the default is still the rules-then-3B cascade, is in the main
[README](../README.md#results).

## What didn't work

- The first export crashed Ollama on every receipt. transformers 5 writes `rope_theta` inside `rope_parameters`, and
  Ollama's converter doesn't look there. `export.py` now copies the base model's config and tokenizer over the merged
  ones.
- Merging in bf16 rounded away 11.7% of the trained change, measured by size. The merge now happens in float32.
- Training on `null` targets (null wherever OCR lost or misread an amount) did what it was meant to on validation: 5
  amounts not in the text instead of 24, and 1 wrong approval instead of 3. But it lost 4 points of totals, the
  bootstrap interval for the difference ran from 0 to 9, and the selection rule picked `keep`. With the printed-total
  rule in place, most of `null`'s safety advantage is now covered for any model.
- The 1.5B with QLoRA. On validation, two of its three epochs auto-approved more wrong totals than the limit, and the
  third was no better on totals than the 0.5B. On test it is level with the 0.5B at twice the latency.
- Ollama's default repeat penalty, and enforcing the schema on every request, both described above.
