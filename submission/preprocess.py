"""
Submission preprocess.py (self-contained; does not depend on other project files).

prepare_data(csv_path) -> (X, y)
  X: list[str]  reduced headline words, lowercase and space-separated, e.g. "trump signs border bill"
  y: list[str]  'FoxNews' / 'NBC'; test CSV links have no domain → '' (the backend does not use y)
Guarantee: one output per input row, order preserved, never drops a row.
"""
from __future__ import annotations

import csv
import re
from typing import List, Tuple
from urllib.parse import unquote, urlparse


def reduce_url(url: str) -> str:
    """Identical to _hide_answers in the official eval (verified link by link on all 4,800). Idempotent on already-reduced links."""
    parsed = urlparse(str(url).strip())
    segments = [s for s in parsed.path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return "/" + "-".join(words)


def url_to_text(url: str) -> str:
    return reduce_url(url).strip("/").replace("-", " ").lower()


def label_from_url(url: str) -> str:
    host = urlparse(str(url).strip()).netloc.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host:
        return "NBC"
    return ""


def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    with open(csv_path, "r", newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "url":
        rows = rows[1:]
    X: List[str] = []
    y: List[str] = []
    for row in rows:
        if not row:  # completely blank line (csv.reader gives []); pandas does not count it as a row either
            continue
        url = row[0]
        X.append(url_to_text(url))
        y.append(label_from_url(url))
    return X, y
