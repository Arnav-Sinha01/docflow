from datetime import date
from decimal import Decimal

import pytest

from docflow.dates import parse_date
from docflow.schemas import parse_amount


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1,234.50", "1234.50"),
        ("1.234,50", "1234.50"),
        ("60.000", "60000"),
        ("Rp 45.500", "45500"),
        ("-5,000", "-5000"),
        ("45.50", "45.50"),
        ("12,5", "12.5"),
        ("1.234.567", "1234567"),
        ("(1,200)", "-1200"),
        ("Rs. 1,499.00", "1499.00"),
        ("$ 12.99", "12.99"),
        ("2", "2"),
        (7, "7"),
    ],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", [None, "", "abc", "--", "Rp"])
def test_parse_amount_rejects_non_amounts(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2024-03-07", date(2024, 3, 7)),
        ("07/03/2024", date(2024, 3, 7)),
        ("7 Mar 2024", date(2024, 3, 7)),
        ("March 7, 2024", date(2024, 3, 7)),
        ("03/27/2024", date(2024, 3, 27)),
        ("07-03-24", date(2024, 3, 7)),
        ("12 Okt 2023", date(2023, 10, 12)),
        ("Date: 31/12/2025 14:05", date(2025, 12, 31)),
        ("nope", None),
        (None, None),
        ("31/02/2024", None),
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected
