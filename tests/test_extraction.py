import httpx
import pytest

from docflow.config import get_settings
from docflow.extract import CascadeExtractor, LLMExtractor, LLMUnavailable, RuleExtractor, build_extractor
from docflow.schemas import Extraction, Receipt
from docflow.validate import validate

from .conftest import ollama_reply

CLEAN = """KOPI KENANGAN
2 Es Kopi Susu 44.000
1 Roti Bakar 18.000
SUBTOTAL 62.000
PB1 10% 6.200
TOTAL 68.200
TUNAI 100.000
KEMBALI 31.800"""


def codes(ex):
    return {i.code for i in ex.issues}


def test_rules_extract_clean_receipt():
    ex = validate(RuleExtractor().extract(CLEAN))
    r = ex.receipt
    assert (r.subtotal, r.tax, r.total, r.cash, r.change) == ("62.000", "6.200", "68.200", "100.000", "31.800")
    assert [(i.name, i.quantity, i.price) for i in r.items] == [("Es Kopi Susu", "2", "44.000"), ("Roti Bakar", "1", "18.000")]
    assert not ex.needs_review


@pytest.mark.parametrize(
    "line,amount",
    [
        ("TOTAL  3717.00", "3717.00"),
        ("TOTAL 1.250.000", "1.250.000"),
        ("Subtotal 60.000", "60.000"),
        ("GST 18%  567.00", "567.00"),
        ("TOTAL Rp 45.500", "Rp 45.500"),
        ("Total 12345", "12345"),
    ],
)
def test_last_amount_takes_whole_numbers(line, amount):
    from docflow.extract.rules import last_amount

    assert last_amount(line) == amount


def test_amount_on_next_line_is_found():
    r = RuleExtractor().extract("SHOP\nTea 10.00\nTOTAL\n10.00").receipt
    assert r.total == "10.00"


@pytest.mark.parametrize(
    "change,issue",
    [
        (dict(total=None), "missing_total"),
        (dict(total="70.000"), "subtotal_vs_total"),
        (dict(change="1.000"), "cash_vs_change"),
        (dict(subtotal="99.000"), "items_vs_subtotal"),
        (dict(total="-5"), "non_positive_total"),
    ],
)
def test_validation_flags_inconsistencies(change, issue):
    base = RuleExtractor().extract(CLEAN).receipt
    ex = validate(Extraction(receipt=base.model_copy(update=change), extractor="test"))
    assert issue in codes(ex) and ex.needs_review


def test_tax_inclusive_totals_reconcile():
    r = Receipt(subtotal="28.182", tax="2.818", total="31.000")
    assert not validate(Extraction(receipt=r, extractor="t")).needs_review
    r2 = Receipt(subtotal="100.00", tax="5.00", total="100.00")  # tax printed but already included
    assert not validate(Extraction(receipt=r2, extractor="t")).needs_review


def test_missing_items_is_only_a_warning():
    ex = validate(Extraction(receipt=Receipt(total="10.00"), extractor="t"))
    assert "no_items" in codes(ex) and not ex.needs_review


# Regressions found by error analysis on the CORD train split (layouts the validation split did not contain).
@pytest.mark.parametrize(
    "text,field,value",
    [
        ("WARUNG SATU\nNasi Goreng 30.000\nEs Teh 18.000\nTotal Item: 2\nTotal. 48.000", "total", "48.000"),
        ("WARUNG SATU\nMie Ayam 25.000\nTotal 1 item 25.000\nTotal Rupiah 27.500", "total", "27.500"),
        ("TOKO DUA\nRamen 50,000\nSUB. TOTAL 50,000\nTAX 5,000\nGRAND TOTAL\nEDC [55,000] 55,000", "subtotal", "50,000"),
        ("TOKO DUA\nRamen 50,000\nSUB. TOTAL 50,000\nTAX 5,000\nGRAND TOTAL\nEDC [55,000] 55,000", "total", "55,000"),
        ("KEDAI TIGA\nRoti Coklat 14,000\nTL 14,000\nCASH 20,000", "total", "14,000"),
        ("KEDAI TIGA\nKopi 22,000\nDUE 22,000", "total", "22,000"),
        ("MART\nPiring 19,500\nDISC ITEM -40%\nAMOUNT -7,800\nSUBTOTAL 11,700\nTOTAL 11,700", "total", "11,700"),
        ("MART\nPiring 19,500\nItem Total: 19,500\nTotal: 21,450", "subtotal", "19,500"),
    ],
)
def test_rules_handle_train_split_layouts(text, field, value):
    assert getattr(RuleExtractor().extract(text).receipt, field) == value


def test_total_below_items_is_flagged_without_subtotal():
    r = Receipt(items=[{"name": "Nasi", "price": "30.000"}, {"name": "Teh", "price": "18.000"}], total="2")
    ex = validate(Extraction(receipt=r, extractor="t"))
    assert "items_exceed_total" in codes(ex) and ex.needs_review
    ok = Receipt(items=[{"name": "Nasi", "price": "30.000"}], total="33.000")  # tax added on top: fine
    assert not validate(Extraction(receipt=ok, extractor="t")).needs_review


def test_llm_extractor_uses_schema_and_parses(scripted_ollama):
    client, sent = scripted_ollama
    client.replies.append(
        ollama_reply({"merchant": "Kopi", "total": "68.200", "items": [{"name": "Es Kopi", "price": "44.000"}]})
    )
    ex = LLMExtractor(get_settings(), client).extract(CLEAN)
    assert ex.receipt.total == "68.200" and ex.attempts == 1 and ex.model == get_settings().model
    body = sent[0]
    assert body["format"]["title"] == "Receipt" and body["options"]["temperature"] == 0 and body["think"] is False


def test_llm_extractor_retries_with_feedback(scripted_ollama):
    client, sent = scripted_ollama
    client.replies += [ollama_reply("not json"), ollama_reply({"total": "1.00"})]
    ex = LLMExtractor(get_settings(), client).extract(CLEAN)
    assert ex.attempts == 2 and "invalid" in sent[1]["messages"][-1]["content"]


def test_llm_extractor_gives_up(scripted_ollama):
    client, _ = scripted_ollama
    client.replies += [ollama_reply("{"), ollama_reply("{")]
    with pytest.raises(ValueError, match="failed validation"):
        LLMExtractor(get_settings(), client).extract(CLEAN)


def test_llm_unavailable(scripted_ollama):
    client, _ = scripted_ollama
    client.replies.append(httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(LLMUnavailable, match="ollama pull"):
        LLMExtractor(get_settings(), client).extract(CLEAN)
    with pytest.raises(LLMUnavailable, match="Cannot reach"):
        LLMExtractor(get_settings()).extract(CLEAN)  # conftest points at a closed port


def test_cascade_skips_llm_when_rules_reconcile(scripted_ollama):
    client, sent = scripted_ollama
    ex = CascadeExtractor(llm=LLMExtractor(get_settings(), client)).extract(CLEAN)
    assert ex.extractor == "cascade:rules" and sent == []


def test_cascade_calls_llm_when_rules_fail(scripted_ollama):
    client, sent = scripted_ollama
    client.replies.append(ollama_reply({"total": "68.200", "subtotal": "62.000", "tax": "6.200"}))
    ex = CascadeExtractor(llm=LLMExtractor(get_settings(), client)).extract("blurry receipt with no keywords 68.200")
    assert ex.extractor == "cascade:llm" and len(sent) == 1 and ex.receipt.total == "68.200"


def test_cascade_falls_back_to_rules_when_llm_down():
    ex = CascadeExtractor(llm=LLMExtractor(get_settings())).extract("no keywords here")
    assert ex.extractor == "cascade:rules(llm-unavailable)" and ex.needs_review


def test_build_extractor():
    assert isinstance(build_extractor("rules"), RuleExtractor)
    with pytest.raises(ValueError):
        build_extractor("magic")
