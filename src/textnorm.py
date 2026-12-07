"""
The single URL-reduction implementation for the whole project. Same logic as _hide_answers in the official eval_project_b.py:
keep the last path segment → strip .html etc. → split on - / _ → drop words containing digits.
Training, crawl cleaning and the submitted preprocess.py must all use this one (the function is copied into the submission).
"""
from __future__ import annotations

import re
from urllib.parse import unquote, urlparse


def reduce_url(url: str) -> str:
    """Full or already-reduced link → '/word-word-word' (same format as the leaderboard test input)"""
    parsed = urlparse(str(url).strip())
    segments = [s for s in parsed.path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return "/" + "-".join(words)


def reduced_words(url: str) -> list[str]:
    return [w for w in reduce_url(url).strip("/").split("-") if w]


def label_from_url(url: str) -> str:
    host = urlparse(str(url).strip()).netloc.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


def section_of(url: str) -> str:
    segs = [s for s in urlparse(str(url).strip()).path.split("/") if s]
    return segs[0] if len(segs) > 1 else ""
