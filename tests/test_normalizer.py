import pytest

from ai_engine.text_processing import (
    AlgerianTextNormalizer,
    NormalizerConfig,
    PronunciationDictionary,
)


@pytest.fixture(scope="module")
def normalizer() -> AlgerianTextNormalizer:
    return AlgerianTextNormalizer()


@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("السعر غير 2500 دج", "السعر غير ألفين وخمسمية دينار"),
        ("Livraison disponible 58 wilayas", "ليفريزون ديسبونيبل ثمنية وخمسين ولاية"),
        ("ب 45.000 DA برك", "ب خمسة وربعين ألف دينار برك"),
        ("1.500دج", "ألف وخمسمية دينار"),
        ("تخفيض ٢٥٪", "تخفيض خمسة وعشرين بالمية"),
        ("promo -20%", "برومو ناقص عشرين بالمية"),
        ("12,5 kg", "ثناش فاصل خمسة كيلو"),
        ("50 Go", "خمسين جيڨا"),
        ("زورنا 7/7", "زورنا سبعة على سبعة"),
        ("الرقم 007", "الرقم زيرو زيرو سبعة"),
        ("wach rakom, 3andna promo", "واش راكم, عندنا برومو"),
        ("مع Ooredoo", "مع أوريدو"),
        ("l'offre spéciale", "لوفر سبيسيال"),
        ("بزااااف مليـــح", "بزاف مليح"),
    ],
)
def test_examples(normalizer: AlgerianTextNormalizer, written: str, spoken: str) -> None:
    assert normalizer.normalize(written).text == spoken


def test_phone_number_is_read_in_pairs(normalizer: AlgerianTextNormalizer) -> None:
    result = normalizer.normalize("اتصل على 0555 12 34 56 اليوم")
    assert result.text == "اتصل على زيرو خمسة، خمسة وخمسين، ثناش، ربعة وثلاثين، ستة وخمسين اليوم"


def test_plain_arabic_text_is_untouched(normalizer: AlgerianTextNormalizer) -> None:
    text = "عرض خاص! الآن تقدر تتحصل على أفضل المنتجات بأسعار ممتازة."
    result = normalizer.normalize(text)
    assert result.text == text
    assert result.changes == []


def test_spelling_variants_reach_one_canonical_form(normalizer: AlgerianTextNormalizer) -> None:
    variants = ["ثلاثة كيلو، هذا أحسن ثمن", "تلاتة كيلو، هدا احسن تمن", "تلاته كيلو، هذا أحسن ثمن"]
    assert {normalizer.normalize(v).text for v in variants} == {"ثلاثة كيلو، هذا أحسن ثمن"}


def test_dialect_profile_decides_the_regional_form() -> None:
    algiers = AlgerianTextNormalizer(NormalizerConfig(dialect="algiers"))
    # Whatever the writer typed, the Algiers voice says the Algiers form.
    assert algiers.normalize("ثلاثة كيلو ب 3000 دج").text == "تلاتة كيلو ب تلات آلاف دينار"
    assert algiers.normalize("تلاتة كيلو ب 3000 دج").text == "تلاتة كيلو ب تلات آلاف دينار"


def test_unknown_dialect_is_rejected() -> None:
    with pytest.raises(ValueError):
        AlgerianTextNormalizer(NormalizerConfig(dialect="atlantis"))


def test_every_change_is_reported(normalizer: AlgerianTextNormalizer) -> None:
    result = normalizer.normalize("السعر 2500 دج عند Condor")
    assert {(c.kind, c.original, c.replacement) for c in result.changes} == {
        ("price", "2500 دج", "ألفين وخمسمية دينار"),
        ("brand", "Condor", "كوندور"),
    }
    assert result.needs_review == []


def test_guessed_words_are_flagged_for_review(normalizer: AlgerianTextNormalizer) -> None:
    result = normalizer.normalize("عندنا climatiseur جديد")
    assert [c.original for c in result.needs_review] == ["climatiseur"]


def test_model_codes_split_letters_and_numbers(normalizer: AlgerianTextNormalizer) -> None:
    assert normalizer.normalize("Samsung A5").text == "سامسونڨ آ خمسة"


def test_ambiguous_word_follows_its_neighbours(normalizer: AlgerianTextNormalizer) -> None:
    # "la" is the French article next to French words and "لا" next to Arabizi ones.
    assert normalizer.normalize("la livraison gratuite").text == "لا ليفريزون ڨراتويت"
    assert normalizer.normalize("la khoya, makanch").text == "لا خويا, ماكانش"


def test_user_dictionary_overrides_everything() -> None:
    dictionary = PronunciationDictionary.default()
    dictionary.add("Zinou Phone", "زينو فون", "brand")
    dictionary.add("livraison", "التوصيل")
    normalizer = AlgerianTextNormalizer(dictionary=dictionary)
    assert (
        normalizer.normalize("Zinou Phone: livraison 58 wilayas").text
        == "زينو فون: التوصيل ثمنية وخمسين ولاية"
    )


def test_keep_strategy_leaves_latin_words() -> None:
    keep = AlgerianTextNormalizer(NormalizerConfig(latin_strategy="keep"))
    result = keep.normalize("Livraison disponible 58 wilayas")
    assert result.text == "Livraison disponible ثمنية وخمسين wilayas"
    assert result.warnings == []


def test_diacritics_can_be_kept() -> None:
    keep = AlgerianTextNormalizer(NormalizerConfig(remove_diacritics=False))
    assert keep.normalize("مَرحبا").text == "مَرحبا"
    assert AlgerianTextNormalizer().normalize("مَرحبا").text == "مرحبا"


def test_centime_price_style() -> None:
    street = AlgerianTextNormalizer(NormalizerConfig(price_style="centime"))
    assert street.normalize("2500 دج").text == "ميتين وخمسين ألف"


def test_provisional_dialect_warns() -> None:
    result = AlgerianTextNormalizer(NormalizerConfig(dialect="oran")).normalize("مرحبا")
    assert any("oran" in w for w in result.warnings)
