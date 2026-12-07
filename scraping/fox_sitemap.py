"""
Collect Fox News links by walking the paginated articles sitemaps listed in https://www.foxnews.com/sitemap.xml.

Usage (from the project root, with .venv active):
  python scraping/fox_sitemap.py --probe            # fetch the index + 1 page to check the structure
  python scraping/fox_sitemap.py                    # full run over all articles pages (~330 pages, ~10 min)
  python scraping/fox_sitemap.py --types articles videos --max-pages 50

Each page is saved as data/raw/fox/<type>_<page>.csv (url, lastmod, sitemap); existing pages are skipped → safe to interrupt and rerun.
No date filtering here (build_dataset.py filters on lastmod); this script collects everything it can.
"""
from __future__ import annotations

import argparse
import html
import re
from urllib.parse import parse_qs, urlparse

from common import RAW_DIR, polite_get, write_rows

INDEX_URL = "https://www.foxnews.com/sitemap.xml"
OUT_DIR = RAW_DIR / "fox"
FIELDS = ["url", "lastmod", "sitemap"]

_BLOCK = re.compile(r"<(url|sitemap)>(.*?)</\1>", re.S | re.I)
_LOC = re.compile(r"<loc>\s*(.*?)\s*</loc>", re.S | re.I)
_LASTMOD = re.compile(r"<lastmod>\s*(.*?)\s*</lastmod>", re.S | re.I)


def parse_sitemap(xml: str) -> list[dict]:
    """Parse a sitemap or sitemap index and return [{loc, lastmod}]. Uses regex rather than an XML library to tolerate namespaces and small format errors."""
    out = []
    for _, body in _BLOCK.findall(xml):
        loc = _LOC.search(body)
        if not loc:
            continue
        lm = _LASTMOD.search(body)
        out.append({"loc": html.unescape(loc.group(1)), "lastmod": lm.group(1) if lm else ""})
    return out


def child_sitemaps(index_xml: str, types: list[str]) -> list[tuple[str, str, int]]:
    """Pick the child sitemaps of the given types from the index and return [(url, type, page)] sorted by page. Entries without a page parameter count as page=1."""
    res = []
    for item in parse_sitemap(index_xml):
        q = parse_qs(urlparse(item["loc"]).query)
        t = (q.get("type") or [""])[0]
        if t in types:
            page = int((q.get("page") or ["1"])[0])
            res.append((item["loc"], t, page))
    return sorted(res, key=lambda x: (x[1], x[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", nargs="+", default=["articles"], help="sitemap types; default is articles only")
    ap.add_argument("--max-pages", type=int, default=0, help="max pages per type, 0 = all")
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--probe", action="store_true", help="fetch only the index and the first child sitemap and print samples")
    ap.add_argument("--start", default="2024-01",
                    help="pages run newest to oldest; stop after 2 consecutive pages whose newest lastmod is before this month")
    args = ap.parse_args()

    r = polite_get(INDEX_URL, delay=0)
    if r is None:
        raise SystemExit("Could not fetch the sitemap index; check the network or whether we are blocked")
    children = child_sitemaps(r.text, args.types)
    print(f"Found {len(children)} child sitemaps in the index (types={args.types})")
    if args.max_pages:
        children = [c for c in children if c[2] <= args.max_pages]

    if args.probe:
        url, t, page = children[0]
        rr = polite_get(url, delay=args.delay)
        items = parse_sitemap(rr.text) if rr else []
        print(f"[probe] {url} → {len(items)} links")
        for it in items[:8]:
            print("   ", it["lastmod"], it["loc"])
        if items:
            lms = sorted(i["lastmod"] for i in items if i["lastmod"])
            print(f"[probe] lastmod range on this page: {lms[0] if lms else '?'} ~ {lms[-1] if lms else '?'}")
        return

    import csv

    total_new = 0
    old_streak: dict[str, int] = {}
    for i, (url, t, page) in enumerate(children, 1):
        if old_streak.get(t, 0) >= 2:
            continue
        out = OUT_DIR / f"{t}_{page:04d}.csv"
        if out.exists():
            with open(out) as f:
                lms = sorted(r["lastmod"] for r in csv.DictReader(f) if r["lastmod"])
        else:
            rr = polite_get(url, delay=args.delay)
            if rr is None:
                continue
            items = parse_sitemap(rr.text)
            rows = [{"url": it["loc"], "lastmod": it["lastmod"], "sitemap": f"{t}:{page}"} for it in items]
            write_rows(out, rows, FIELDS)
            total_new += len(rows)
            lms = sorted(x["lastmod"] for x in rows if x["lastmod"])
            rng = f"{lms[0][:10]}~{lms[-1][:10]}" if lms else "no-lastmod"
            print(f"[{i}/{len(children)}] {t} p{page}: {len(rows)} links ({rng})  new so far {total_new}", flush=True)
        # The newest date on this page is before --start → count it; stop this type after two in a row
        if lms and lms[-1][:7] < args.start:
            old_streak[t] = old_streak.get(t, 0) + 1
            if old_streak[t] >= 2:
                print(f"{t}: 2 consecutive pages before {args.start}, stopping.")
        else:
            old_streak[t] = 0
    print(f"Done. Files are in {OUT_DIR}")


if __name__ == "__main__":
    main()
