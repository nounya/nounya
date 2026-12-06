"""Algerian Text Processing Engine."""

from .dialects import PROFILES, DialectProfile, get_profile
from .lexicon import DictionaryEntry, LexiconReport, PronunciationDictionary, SpellingLexicon
from .normalizer import AlgerianTextNormalizer, Change, NormalizationResult, NormalizerConfig
from .numbers import number_to_words, phone_to_words, price_to_words
from .segmenter import Segment, max_segment_bytes, segment_text

__all__ = [
    "PROFILES",
    "AlgerianTextNormalizer",
    "Change",
    "DialectProfile",
    "DictionaryEntry",
    "LexiconReport",
    "NormalizationResult",
    "NormalizerConfig",
    "PronunciationDictionary",
    "Segment",
    "SpellingLexicon",
    "get_profile",
    "max_segment_bytes",
    "number_to_words",
    "phone_to_words",
    "price_to_words",
    "segment_text",
]
