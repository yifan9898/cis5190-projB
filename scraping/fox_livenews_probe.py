"""
Probe whether Fox live-news (live blogs) has a listing page on foxnews.com that can be walked.
Requests only a few pages and prints how many /live-news/ links each one yields and whether it has a page parameter.

Usage: python scraping/fox_livenews_probe.py
"""
from __future__ import annotations

import re
from urllib.parse import urljoin

from common import polite_get

CANDIDATES = [
    "https://www.foxnews.com/live-news",
    "https://www.foxnews.com/category/live-news",
    "https://www.foxnews.com/category/live-news?page=2",
    "https://www.foxnews.com/category/live-news?page=50",
]


def main() -> None:
    for u in CANDIDATES:
        r = polite_get(u, delay=1.5, retries=2)
        if r is None:
            print(f"[x] {u} → not fetched (404/refused)")
            continue
        links = sorted({urljoin(u, h).split("?")[0] for h in re.findall(r'href="([^"]*/live-news/[^"#]+)"', r.text)})
        pages = sorted(set(re.findall(r'[?&]page=(\d+)', r.text)), key=int)[:10]
        print(f"[ok] {u} → HTML {len(r.text)} bytes, {len(links)} /live-news/ links, page= params on page: {pages}")
        for l in links[:6]:
            print("     ", l)


if __name__ == "__main__":
    main()
