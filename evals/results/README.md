# DocFlow extraction eval: CORD-v2 test split

100 real Indonesian receipts (CC-BY-4.0). *Gold OCR* uses the dataset's own text, so it isolates extraction. *RapidOCR* runs the full pipeline from the photo.

| Extractor | OCR | Total acc. | Field F1 (micro) | Item F1 | Auto-approved | Total acc. when auto-approved | LLM calls | Extraction p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | gold | 82.0% | 0.875 | 0.779 | 67% | 97.0% | 0% | 0.1 ms / 0.2 ms |
| LLM only (`qwen2.5:3b`) | gold | 75.0% | 0.817 | 0.712 | 42% | 97.6% | 100% | 8.3 s / 17.6 s |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) | gold | 88.0% | 0.894 | 0.813 | 77% | 97.4% | 33% | 0.2 ms / 12.9 s |
| Regex baseline | rapidocr | 66.0% | 0.768 | 0.618 | 45% | 95.6% | 0% | 0.3 ms / 0.7 ms |
| LLM only (`qwen2.5:3b`) | rapidocr | 65.0% | 0.735 | 0.555 | 28% | 100.0% | 100% | 7.4 s / 18.0 s |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) | rapidocr | 72.0% | 0.791 | 0.595 | 54% | 96.3% | 55% | 5.2 s / 16.6 s |

## Per-field F1

| Extractor | OCR | total | subtotal | tax | service_charge | discount | cash | change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | gold | 0.90 | 0.89 | 0.90 | 0.76 | 0.71 | 0.87 | 0.85 |
| LLM only | gold | 0.86 | 0.74 | 0.71 | 0.69 | 0.40 | 0.86 | 0.95 |
| Cascade (rules → LLM on failure) | gold | 0.94 | 0.88 | 0.86 | 0.83 | 0.75 | 0.87 | 0.91 |
| Regex baseline | rapidocr | 0.77 | 0.83 | 0.70 | 0.70 | 0.57 | 0.85 | 0.67 |
| LLM only | rapidocr | 0.76 | 0.67 | 0.54 | 0.72 | 0.50 | 0.83 | 0.80 |
| Cascade (rules → LLM on failure) | rapidocr | 0.81 | 0.80 | 0.66 | 0.75 | 0.71 | 0.88 | 0.74 |

Field F1 counts a wrong value as both a false positive and a false negative. Items match on an identical line price plus a similar name (token-set ratio ≥ 70). *Auto-approved* = no validation errors (total present, arithmetic reconciles). Those receipts skip the human review queue. Latency is extraction only (OCR text is cached between runs); the LLM ran locally on a 4 GB laptop GPU.
