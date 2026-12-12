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


SUFFIXES = (
    "istically", "istic", "ations", "ation", "ively", "ive", "ings", "ing",
    "ists", "ist", "ical", "ic", "ness", "ers", "er", "ed", "es", "s",
)


def stem(word: str) -> str:
    """Crude suffix stripping: 'artistic' and 'arts' -> 'art', 'rhythmic' -> 'rhythm'."""
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def shares_a_stem(first: str, second: str) -> bool:
    """True when the two texts share a content word, ignoring endings."""
    a = {stem(word)[:6] for word in content_words(first)}
    b = {stem(word)[:6] for word in content_words(second)}
    return bool(a & b)


# Words nearly every art topic contains; they say nothing about which topic it is.
GENERIC_TOPIC_STEMS = frozenset(
    {"art", "artwor", "paint", "techni", "moveme", "style", "styl", "concep", "visual"}
)


def _stems(text: str) -> set[str]:
    return {stem(word)[:6] for word in content_words(text)} - GENERIC_TOPIC_STEMS


def stem_similarity(first: str, second: str) -> float:
    """Overlap of topic words, ignoring endings and generic art words.

    'Realism in art' vs 'Realism (arts)' -> 1.0; 'Chiaroscuro' vs 'Sfumato' -> 0.0.
    """
    a, b = _stems(first), _stems(second)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
