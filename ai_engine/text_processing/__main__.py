"""Try the text engine from a terminal:

python -m ai_engine.text_processing "السعر غير 2500 دج" --dialect algiers
"""

from __future__ import annotations

import argparse

from .dialects import PROFILES
from .normalizer import AlgerianTextNormalizer, NormalizerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Show how the voice will read a text.")
    parser.add_argument("text")
    parser.add_argument("--dialect", default="alg_standard", choices=sorted(PROFILES))
    parser.add_argument("--price-style", default="dinar", choices=["dinar", "centime"])
    parser.add_argument("--latin", default="transliterate", choices=["transliterate", "keep"])
    args = parser.parse_args()

    config = NormalizerConfig(dialect=args.dialect, price_style=args.price_style, latin_strategy=args.latin)
    result = AlgerianTextNormalizer(config).normalize(args.text)
    print(result.text)
    for change in result.changes:
        flag = "  (guess, please confirm)" if change.confidence == "low" else ""
        print(f"  [{change.kind}] {change.original} -> {change.replacement}{flag}")
    for warning in result.warnings:
        print(f"  warning: {warning}")


if __name__ == "__main__":
    main()
