"""Cheap word-overlap similarity, used to catch the artist repeating itself."""

import re

WORD_PATTERN = re.compile(r"[a-z0-9']{3,}")
STOP_WORDS = frozenset(
    "the and for with that this from into its are was were has have had but not you "
    "your our out can will more most also than then them they their there these those "
    "which while what when where who how all any about over such very just".split()
)


def content_words(text: str) -> set[str]:
    """Lower-cased words of three or more letters, minus common filler words."""
    return {word for word in WORD_PATTERN.findall(text.casefold()) if word not in STOP_WORDS}


def similarity(first: str, second: str) -> float:
    """Jaccard overlap of content words: 1.0 for the same words, 0.0 for none shared."""
    a, b = content_words(first), content_words(second)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
