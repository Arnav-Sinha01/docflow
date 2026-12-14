# DocFlow extraction eval: CORD-v2 test split

100 real Indonesian receipts (CC-BY-4.0). *Gold OCR* uses the dataset's own text, so it isolates extraction. *RapidOCR* runs the full pipeline from the photo.

| Extractor | OCR | Total acc. | Field F1 (micro) | Item F1 | Auto-approved | Total acc. when auto-approved | LLM calls | Extraction p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | gold | 82.0% | 0.875 | 0.779 | 67% | 97.0% | 0% | 0.1 ms / 0.2 ms |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) | gold | 88.0% | 0.894 | 0.813 | 77% | 97.4% | 33% | 0.2 ms / 12.9 s |

## Per-field F1

| Extractor | OCR | total | subtotal | tax | service_charge | discount | cash | change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | gold | 0.90 | 0.89 | 0.90 | 0.76 | 0.71 | 0.87 | 0.85 |
| Cascade (rules → LLM on failure) | gold | 0.94 | 0.88 | 0.86 | 0.83 | 0.75 | 0.87 | 0.91 |

Field F1 counts a wrong value as both a false positive and a false negative. Items match on an identical line price plus a similar name (token-set ratio ≥ 70). *Auto-approved* = no validation errors (total present, arithmetic reconciles). Those receipts skip the human review queue. Latency is extraction only (OCR text is cached between runs); the LLM ran locally on a 4 GB laptop GPU.
