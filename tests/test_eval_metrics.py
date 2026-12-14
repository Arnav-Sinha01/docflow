from evals.metrics import field_counts, match_items, prf


def test_field_counts():
    gold = {"total": "60.000", "tax": "5.455", "cash": None, "discount": "-1.000"}
    pred = {"total": "60,000", "tax": "5.000", "cash": "60.000", "discount": "1.000"}
    c = field_counts(pred, gold)
    assert c["total"] == (1, 0, 0) and c["tax"] == (0, 1, 1) and c["cash"] == (0, 1, 0) and c["discount"] == (1, 0, 0)
    assert c["change"] == (0, 0, 0)


def test_items_match_on_price_and_fuzzy_name():
    gold = [{"name": "ES KOPI SUSU", "price": "22.000"}, {"name": "ROTI", "price": "18.000"}]
    pred = [
        {"name": "Es Kopi Susu Gula Aren", "price": "22.000"},
        {"name": "ROTI", "price": "19.000"},
        {"name": "X", "price": "1"},
    ]
    assert match_items(pred, gold) == (1, 2, 1)


def test_prf():
    assert prf(0, 0, 0)["f1"] == 0.0
    assert prf(3, 1, 1)["f1"] == 0.75
