import json

import pytest

from docflow.config import get_settings
from docflow.extract import CascadeExtractor, FineTunedExtractor, LLMExtractor, build_extractor
from docflow.extract.finetuned import SYSTEM, ReceiptAmounts, target_json, user_message
from docflow.schemas import Extraction, LineItem, Receipt
from docflow.validate import validate

from .conftest import ollama_reply

NO_KEYWORDS = "WARUNG SARI 12/05/2024\nNasi Goreng 25.000\n2 Es Teh 10.000\n35.000"
AMOUNTS = {
    "items": [
        {"name": "Nasi Goreng", "quantity": None, "price": "25.000"},
        {"name": "Es Teh", "quantity": "2", "price": "10.000"},
    ],
    "subtotal": None,
    "discount": None,
    "service_charge": None,
    "tax": None,
    "total": "35.000",
    "cash": None,
    "change": None,
}


def test_target_json_matches_the_served_schema():
    gold = {"items": [{"name": "Es Teh", "quantity": "2", "price": "10.000"}], "total": "10.000", "tax": None}
    target = json.loads(target_json(gold))
    assert list(target) == list(ReceiptAmounts.model_fields)  # same keys, same order as the constrained schema
    assert target["items"] == [{"name": "Es Teh", "quantity": "2", "price": "10.000"}] and target["total"] == "10.000"


def test_finetuned_sends_the_training_prompt_and_merges_header_fields(scripted_ollama):
    client, sent = scripted_ollama
    client.replies.append(ollama_reply(AMOUNTS))
    ex = FineTunedExtractor(get_settings(), client).extract(NO_KEYWORDS)
    msgs = sent[0]["messages"]
    assert msgs == [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(NO_KEYWORDS)}]
    assert sent[0]["model"] == get_settings().ft_model and len(sent) == 1 and "format" not in sent[0]
    assert ex.attempts == 1
    assert ex.receipt.total == "35.000" and len(ex.receipt.items) == 2
    assert ex.receipt.merchant == "WARUNG SARI 12/05/2024" and ex.receipt.date == "12/05/2024"  # from the rules


@pytest.mark.parametrize("bad", ["{not json", '{"total": "35.000"}', json.dumps(AMOUNTS | {"items": [{"name": "Es Teh"}]})])
def test_finetuned_retries_with_the_schema_when_the_shape_is_wrong(scripted_ollama, bad):
    client, sent = scripted_ollama
    client.replies += [ollama_reply(bad), ollama_reply(AMOUNTS)]
    ex = FineTunedExtractor(get_settings(), client).extract(NO_KEYWORDS)
    assert ex.attempts == 2 and len(ex.receipt.items) == 2 and ex.receipt.total == "35.000"
    assert "format" not in sent[0] and "merchant" not in sent[1]["format"]["properties"]
    assert all(0 < s["options"]["num_predict"] <= s["options"]["num_ctx"] for s in sent)  # neither request can run forever


def test_finetuned_rejects_invalid_output(scripted_ollama):
    client, sent = scripted_ollama
    client.replies += [ollama_reply("{not json"), ollama_reply("{not json")]
    with pytest.raises(ValueError, match="failed validation"):
        FineTunedExtractor(get_settings(), client).extract(NO_KEYWORDS)
    assert len(sent) == 2


def test_cascade_stops_at_the_small_model_when_it_reconciles(scripted_ollama):
    client, sent = scripted_ollama
    client.replies.append(ollama_reply(AMOUNTS))
    cascade = CascadeExtractor(models=[FineTunedExtractor(get_settings(), client), LLMExtractor(get_settings(), client)])
    ex = cascade.extract(NO_KEYWORDS)
    assert ex.extractor == "cascade:ft" and ex.stages_tried == ["ft"] and len(sent) == 1 and not ex.needs_review


def test_cascade_escalates_to_the_big_model(scripted_ollama):
    client, sent = scripted_ollama
    wrong = dict(AMOUNTS, total="5.000")  # line items exceed the total: blocked
    client.replies += [ollama_reply(wrong), ollama_reply(dict(AMOUNTS, merchant="WARUNG SARI"))]
    cascade = CascadeExtractor(models=[FineTunedExtractor(get_settings(), client), LLMExtractor(get_settings(), client)])
    ex = cascade.extract(NO_KEYWORDS)
    assert ex.extractor == "cascade:llm" and ex.stages_tried == ["ft", "llm"] and ex.receipt.total == "35.000"


def test_cascade_escalates_when_the_small_models_total_is_not_printed(scripted_ollama):
    client, sent = scripted_ollama
    repaired = dict(AMOUNTS, items=[{"name": "Nasi Goreng", "quantity": None, "price": "36.000"}], total="36.000")
    client.replies += [ollama_reply(repaired), ollama_reply(dict(AMOUNTS, merchant="WARUNG SARI"))]
    cascade = CascadeExtractor(models=[FineTunedExtractor(get_settings(), client), LLMExtractor(get_settings(), client)])
    ex = cascade.extract(NO_KEYWORDS)
    assert ex.stages_tried == ["ft", "llm"] and ex.receipt.total == "35.000" and not ex.needs_review


def test_cascade_reports_every_model_it_tried_when_all_fail(scripted_ollama):
    client, _ = scripted_ollama
    client.replies += [ollama_reply("{bad")] * 4  # each model asks twice
    cascade = CascadeExtractor(models=[FineTunedExtractor(get_settings(), client), LLMExtractor(get_settings(), client)])
    ex = cascade.extract(NO_KEYWORDS)
    assert ex.extractor == "cascade:rules(ft+llm-rejected)" and ex.needs_review


def test_build_cascade_ft():
    ex = build_extractor("cascade-ft")
    assert [m.name for m in ex.models] == ["ft", "llm"]


def test_total_that_is_not_in_the_text_needs_review():
    text = "NASI GORENG 25.000\nTOTAL 2S.000"  # OCR read the total as 2S.000
    receipt = Receipt(items=[LineItem(name="NASI GORENG", price="25.000")], total="27.500")
    codes = [i.code for i in validate(Extraction(receipt=receipt, extractor="t"), text=text).issues]
    assert codes == ["total_not_in_text"]
    printed = receipt.model_copy(update={"total": "25,000"})  # same number, other separator
    assert not validate(Extraction(receipt=printed, extractor="t"), text=text).needs_review
    assert not validate(Extraction(receipt=receipt, extractor="t")).needs_review  # no text: a human correction
