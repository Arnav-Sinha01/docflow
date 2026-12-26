# DocFlow extraction eval: CORD-v2 test split

100 real Indonesian receipts (CC-BY-4.0). *Gold OCR* uses the dataset's own text, so it isolates extraction. *RapidOCR* runs the full pipeline from the photo.

| Extractor | OCR | Total acc. | Field F1 (micro) | Item F1 | Auto-approved | Total acc. when auto-approved | Fine-tuned calls | 3B calls | Extraction p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | gold | 82.0% | 0.875 | 0.779 | 67% | 97.0% | 0% | 0% | 0.1 ms / 0.2 ms |
| Regex baseline [v2] | gold | 82.0% | 0.875 | 0.779 | 67% | 97.0% | 0% | 0% | 0.4 ms / 0.9 ms |
| LLM only (`qwen2.5:3b`) | gold | 75.0% | 0.817 | 0.712 | 42% | 97.6% | 0% | 100% | 8.3 s / 17.6 s |
| LLM only (`qwen2.5:3b`) [v2] | gold | 80.0% | 0.838 | 0.689 | 45% | 100.0% | 0% | 100% | 9.7 s / 19.4 s |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) | gold | 88.0% | 0.894 | 0.813 | 77% | 97.4% | 0% | 33% | 0.2 ms / 12.9 s |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) [v2] | gold | 90.0% | 0.904 | 0.798 | 78% | 97.4% | 0% | 33% | 0.8 ms / 17.2 s |
| Short amounts prompt, one model (`docflow-receipts-0.5b`) | gold | 95.0% | 0.963 | 0.920 | 82% | 96.3% | 100% | 0% | 0.8 s / 1.8 s |
| Short amounts prompt, one model (`docflow-receipts-1.5b`) | gold | 94.0% | 0.962 | 0.943 | 88% | 95.5% | 100% | 0% | 1.6 s / 3.7 s |
| Short amounts prompt, one model (`qwen2.5-0.5b-base-q8`) | gold | 44.0% | 0.368 | 0.339 | 4% | 100.0% | 100% | 0% | 8.2 s / 188.3 s |
| Short amounts prompt, one model (`qwen2.5:3b`) | gold | 76.0% | 0.753 | 0.634 | 51% | 96.1% | 100% | 0% | 9.7 s / 22.5 s |
| Cascade (rules → fine-tuned → 3B) (`docflow-receipts-0.5b+qwen2.5:3b`) | gold | 92.0% | 0.930 | 0.846 | 90% | 96.7% | 33% | 10% | 1.0 ms / 11.4 s |
| Regex baseline | rapidocr | 66.0% | 0.768 | 0.618 | 45% | 95.6% | 0% | 0% | 0.3 ms / 0.7 ms |
| Regex baseline [v2] | rapidocr | 66.0% | 0.768 | 0.618 | 45% | 95.6% | 0% | 0% | 0.4 ms / 0.8 ms |
| LLM only (`qwen2.5:3b`) | rapidocr | 65.0% | 0.735 | 0.555 | 28% | 100.0% | 0% | 100% | 7.4 s / 18.0 s |
| LLM only (`qwen2.5:3b`) [v2] | rapidocr | 67.0% | 0.759 | 0.568 | 31% | 100.0% | 0% | 100% | 8.2 s / 20.2 s |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) | rapidocr | 72.0% | 0.791 | 0.595 | 54% | 96.3% | 0% | 55% | 5.2 s / 16.6 s |
| Cascade (rules → LLM on failure) (`qwen2.5:3b`) [v2] | rapidocr | 74.0% | 0.808 | 0.590 | 55% | 96.4% | 0% | 55% | 5.5 s / 20.7 s |
| Short amounts prompt, one model (`docflow-receipts-0.5b`) | rapidocr | 85.0% | 0.898 | 0.787 | 67% | 97.0% | 100% | 0% | 0.7 s / 1.9 s |
| Short amounts prompt, one model (`docflow-receipts-1.5b`) | rapidocr | 86.0% | 0.879 | 0.732 | 62% | 95.2% | 100% | 0% | 1.5 s / 3.5 s |
| Short amounts prompt, one model (`qwen2.5-0.5b-base-q8`) | rapidocr | 39.0% | 0.324 | 0.259 | 0% | n/a | 100% | 0% | 7.5 s / 173.2 s |
| Short amounts prompt, one model (`qwen2.5:3b`) | rapidocr | 61.0% | 0.648 | 0.469 | 36% | 97.2% | 100% | 0% | 8.9 s / 21.0 s |
| Cascade (rules → fine-tuned → 3B) (`docflow-receipts-0.5b+qwen2.5:3b`) | rapidocr | 82.0% | 0.847 | 0.655 | 72% | 95.8% | 55% | 29% | 0.6 s / 18.6 s |

## Per-field F1

| Extractor | OCR | total | subtotal | tax | service_charge | discount | cash | change |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Regex baseline | gold | 0.90 | 0.89 | 0.90 | 0.76 | 0.71 | 0.87 | 0.85 |
| Regex baseline | gold | 0.90 | 0.89 | 0.90 | 0.76 | 0.71 | 0.87 | 0.85 |
| LLM only | gold | 0.86 | 0.74 | 0.71 | 0.69 | 0.40 | 0.86 | 0.95 |
| LLM only | gold | 0.90 | 0.75 | 0.75 | 0.81 | 0.50 | 0.86 | 0.95 |
| Cascade (rules → LLM on failure) | gold | 0.94 | 0.88 | 0.86 | 0.83 | 0.75 | 0.87 | 0.91 |
| Cascade (rules → LLM on failure) | gold | 0.96 | 0.90 | 0.89 | 0.88 | 0.75 | 0.87 | 0.90 |
| Short amounts prompt, one model | gold | 0.98 | 0.96 | 0.98 | 1.00 | 0.91 | 0.94 | 0.96 |
| Short amounts prompt, one model | gold | 0.97 | 0.95 | 0.98 | 0.92 | 0.80 | 0.95 | 0.99 |
| Short amounts prompt, one model | gold | 0.59 | 0.40 | 0.13 | 0.07 | 0.04 | 0.47 | 0.46 |
| Short amounts prompt, one model | gold | 0.87 | 0.73 | 0.53 | 0.50 | 0.33 | 0.76 | 0.85 |
| Cascade (rules → fine-tuned → 3B) | gold | 0.96 | 0.94 | 0.94 | 0.96 | 0.83 | 0.88 | 0.91 |
| Regex baseline | rapidocr | 0.77 | 0.83 | 0.70 | 0.70 | 0.57 | 0.85 | 0.67 |
| Regex baseline | rapidocr | 0.77 | 0.83 | 0.70 | 0.70 | 0.57 | 0.85 | 0.67 |
| LLM only | rapidocr | 0.76 | 0.67 | 0.54 | 0.72 | 0.50 | 0.83 | 0.80 |
| LLM only | rapidocr | 0.79 | 0.71 | 0.52 | 0.80 | 0.43 | 0.85 | 0.82 |
| Cascade (rules → LLM on failure) | rapidocr | 0.81 | 0.80 | 0.66 | 0.75 | 0.71 | 0.88 | 0.74 |
| Cascade (rules → LLM on failure) | rapidocr | 0.84 | 0.86 | 0.65 | 0.83 | 0.67 | 0.85 | 0.75 |
| Short amounts prompt, one model | rapidocr | 0.88 | 0.94 | 0.84 | 0.92 | 0.80 | 0.92 | 0.89 |
| Short amounts prompt, one model | rapidocr | 0.90 | 0.88 | 0.84 | 0.92 | 0.67 | 0.88 | 0.89 |
| Short amounts prompt, one model | rapidocr | 0.52 | 0.35 | 0.11 | 0.10 | 0.07 | 0.45 | 0.32 |
| Short amounts prompt, one model | rapidocr | 0.73 | 0.63 | 0.46 | 0.55 | 0.31 | 0.68 | 0.66 |
| Cascade (rules → fine-tuned → 3B) | rapidocr | 0.88 | 0.89 | 0.76 | 0.83 | 0.67 | 0.88 | 0.78 |

Field F1 counts a wrong value as both a false positive and a false negative. Items match on an identical line price plus a similar name (token-set ratio ≥ 70). *Auto-approved* = no validation errors (total present, arithmetic reconciles). Those receipts skip the human review queue. Latency is extraction only (OCR text is cached between runs); the LLM ran locally on a 4 GB laptop GPU.
