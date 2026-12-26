# Test fixtures

`cord_dev20.json` holds receipts 0 to 19 of the validation split of CORD v2 (Park et al., 2019, *CORD: A
Consolidated Receipt Dataset for Post-OCR Parsing*, https://huggingface.co/datasets/naver-clova-ix/cord-v2),
licensed CC BY 4.0. Changes from the original: the labels are reduced and renamed to DocFlow's receipt fields by
`evals/prepare_cord.py`, the dataset's OCR words are regrouped into text rows, and `rapidocr_text` is new text from
running RapidOCR on the original photos. The file is shared under the same licence.
