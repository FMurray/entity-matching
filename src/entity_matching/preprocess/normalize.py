from __future__ import annotations

import re
from typing import Iterable


_whitespace_re = re.compile(r"\s+")


def normalize_text(s: str | None) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = _whitespace_re.sub(" ", s)
    return s


def normalize_texts(values: Iterable[str | None]) -> list[str]:
    return [normalize_text(v) for v in values]


