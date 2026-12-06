import pytest

from ai_engine.text_processing import PronunciationDictionary, SpellingLexicon
from ai_engine.text_processing.chars import clean_characters, fold
from ai_engine.text_processing.latin import arabizi_to_arabic, french_to_arabic, guess_language, spell_acronym


def test_fold_merges_spelling_variants() -> None:
    assert fold("ثلاثة") == fold("تلاتة") == fold("تلاته") == fold("ثلاااثة")
    assert fold("أحسن") == fold("احسن")
    assert fold("ڨاع") == fold("قاع")
    assert fold("كبير") != fold("كثير")


def test_clean_characters() -> None:
    assert clean_characters("٢٥٠٠  دج") == "2500 دج"
    assert clean_characters("مليـــح") == "مليح"
    assert clean_characters("ﻻ") == "لا"
    assert clean_characters("1000") == "1000"
    assert clean_characters("مرحبا ،كيفاش") == "مرحبا، كيفاش"


def test_spelling_lexicon_keeps_canonical_and_unknown_words() -> None:
    lexicon = SpellingLexicon(["ثلاثة"])
    assert lexicon.canonical("تلاتة") == "ثلاثة"
    assert lexicon.canonical("ثلاثة") is None
    assert lexicon.canonical("خبز") is None


def test_lexicon_learned_from_corpus() -> None:
    corpus = ["هذا مليح بزاف", "هذا رخيص", "هدا غالي", "كثير منهم", "كتير منهم"]
    lexicon, report = SpellingLexicon.from_corpus(corpus, min_count=2, min_share=0.6)
    # "هذا" wins 2 to 1 and becomes canonical; the 1-1 tie is left for a reviewer.
    assert lexicon.canonical("هدا") == "هذا"
    assert fold("كثير") in report.conflicts
    assert lexicon.canonical("كتير") is None


def test_lexicon_round_trip(tmp_path) -> None:
    path = tmp_path / "lexicon.json"
    SpellingLexicon(["ثلاثة", "هذا"]).save(path)
    assert SpellingLexicon.from_file(path).canonical("هدا") == "هذا"


def test_dictionary_add_remove_and_persist(tmp_path) -> None:
    dictionary = PronunciationDictionary()
    dictionary.add("Mon Shop", "مون شوب", "brand")
    dictionary.add("Zed", "زاد")
    assert dictionary.lookup("ZED").spoken == "زاد"
    assert dictionary.lookup_phrase("mon shop").spoken == "مون شوب"
    path = tmp_path / "dict.json"
    dictionary.save(path)
    loaded = PronunciationDictionary.from_file(path)
    assert loaded.remove("Zed") and loaded.lookup("Zed") is None
    with pytest.raises(ValueError):
        dictionary.add("x", " ")


@pytest.mark.parametrize(
    ("word", "arabic"),
    [
        ("livraison", "ليفريزون"),
        ("disponible", "ديسبونيبل"),
        ("gratuit", "ڨراتوي"),
        ("promotion", "بروموسيون"),
        ("service", "سيرفيس"),
        ("commande", "كوموند"),
        ("nouveau", "نوفو"),
        ("produits", "برودوي"),
        ("l'agence", "لاجونس"),
    ],
)
def test_french_rules(word: str, arabic: str) -> None:
    assert french_to_arabic(word) == arabic


@pytest.mark.parametrize(
    ("word", "arabic"),
    [("wach", "واش"), ("3lach", "علاش"), ("bzaf", "بزاف"), ("9bel", "قبل"), ("khoya", "خويا")],
)
def test_arabizi_rules(word: str, arabic: str) -> None:
    assert arabizi_to_arabic(word) == arabic


def test_language_guess_and_acronyms() -> None:
    assert guess_language("3andna") == "arabizi"
    assert guess_language("réduction") == "french"
    assert guess_language("tabla") is not None or guess_language("tabl") is None
    assert spell_acronym("SMS") == "إس إم إس"
