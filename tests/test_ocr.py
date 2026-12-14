import pytest

from docflow.ocr import Box, UnsupportedDocument, group_rows, read_document
from docflow.samples import receipt_pdf, receipt_png


def test_group_rows_keeps_columns_on_one_line():
    boxes = [
        Box("45.000", 200, 10, 240, 22),
        Box("Coffee", 10, 12, 60, 24),
        Box("TOTAL", 10, 40, 50, 52),
        Box("45.000", 200, 41, 240, 53),
    ]
    assert group_rows(boxes) == ["Coffee 45.000", "TOTAL 45.000"]


def test_pdf_text_layer_is_read_directly():
    res = read_document(receipt_pdf(), "r.pdf")
    assert res.source == "pdf-text" and "TOTAL" in res.text and res.pages == 1


def test_unsupported_type():
    with pytest.raises(UnsupportedDocument):
        read_document(b"hello", "notes.docx")


def test_image_goes_through_ocr():
    res = read_document(receipt_png(), "r.png")
    assert res.source == "ocr" and "TOTAL" in res.text.upper() and res.mean_confidence > 0.5
