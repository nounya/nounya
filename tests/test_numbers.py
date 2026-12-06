import pytest

from ai_engine.text_processing.numbers import (
    decimal_to_words,
    digits_to_words,
    number_to_words,
    phone_to_words,
    price_to_words,
)


@pytest.mark.parametrize(
    ("number", "spoken"),
    [
        (0, "صفر"),
        (2, "زوج"),
        (11, "حداش"),
        (22, "ثنين وعشرين"),
        (58, "ثمنية وخمسين"),
        (100, "مية"),
        (101, "مية وواحد"),
        (999, "تسعمية وتسعة وتسعين"),
        (1000, "ألف"),
        (2500, "ألفين وخمسمية"),
        (3000, "ثلاث آلاف"),
        (11000, "حداش ألف"),
        (105000, "مية وخمس آلاف"),
        (1250000, "مليون وميتين وخمسين ألف"),
        (2000000, "زوج ملاين"),
    ],
)
def test_number_to_words(number: int, spoken: str) -> None:
    assert number_to_words(number) == spoken


def test_negative_and_too_large() -> None:
    assert number_to_words(-5) == "ناقص خمسة"
    with pytest.raises(ValueError):
        number_to_words(10**12)


def test_decimal() -> None:
    assert decimal_to_words(12, "5") == "ثناش فاصل خمسة"
    assert decimal_to_words(3, "05") == "ثلاثة فاصل صفر خمسة"
    assert decimal_to_words(7, "00") == "سبعة"


def test_price_styles() -> None:
    assert price_to_words(2500) == "ألفين وخمسمية دينار"
    assert price_to_words(5) == "خمسة دنانير"
    assert price_to_words(2) == "زوج دنانير"
    # Street convention: the amount is counted in centimes and the unit is dropped.
    assert price_to_words(2500, "centime") == "ميتين وخمسين ألف"


def test_phone_numbers() -> None:
    assert phone_to_words("0555123456") == "زيرو خمسة، خمسة وخمسين، ثناش، ربعة وثلاثين، ستة وخمسين"
    assert phone_to_words("021123456").startswith("زيرو واحد وعشرين، ثناش")
    assert digits_to_words("007") == "زيرو زيرو سبعة"
