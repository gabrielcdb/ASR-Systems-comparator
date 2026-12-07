"""Text normalisation applied to references and hypotheses before scoring."""

from __future__ import annotations

import re
import unicodedata

# Right/left single quotation marks, modifier letter apostrophe and backtick -> "'".
_APOSTROPHES = str.maketrans(dict.fromkeys(map(chr, (0x2019, 0x2018, 0x02BC, 0x60)), "'"))
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str, *, lowercase: bool = True, strip_punctuation: bool = True) -> str:
    """Normalise ``text`` so that formatting differences are not counted as errors.

    - Unicode NFC normalisation (so ``e`` + combining accent equals ``é``), typographic
      apostrophes folded to ``'``;
    - lower-casing (optional);
    - punctuation replaced by spaces (optional). Underscores also become spaces
      (Julius grammars use ``shoot_at``-style tokens); apostrophes are kept when they sit
      between two letters (``didn't``, ``d'agir``) and dropped otherwise;
    - whitespace collapsed and stripped.
    """
    text = unicodedata.normalize("NFC", text).translate(_APOSTROPHES)
    if lowercase:
        text = text.lower()
    if strip_punctuation:
        chars: list[str] = []
        for i, ch in enumerate(text):
            if ch == "'":
                prev_ok = i > 0 and text[i - 1].isalnum()
                next_ok = i + 1 < len(text) and text[i + 1].isalnum()
                chars.append(ch if prev_ok and next_ok else " ")
            elif unicodedata.category(ch).startswith(("P", "S")):
                chars.append(" ")
            else:
                chars.append(ch)
        text = "".join(chars)
    return _WHITESPACE.sub(" ", text).strip()
