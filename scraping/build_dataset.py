"""
Clean and merge data/raw/fox/*.csv and data/raw/nbc/*.csv into a training set, and print a data report.

Usage:
  python scraping/build_dataset.py                          # default 2024-01 ~ 2025-12, balanced per month
  python scraping/build_dataset.py --balance total          # balance overall totals only, not per month
  python scraping/build_dataset.py --start 2023-01 --end 2026-06

Outputs:
  data/scraped_clean.csv   scraped data (url,label,source,month,section,reduced,n_words)
  data/combined_train.csv  a single url column = provided train_split + scraped data, ready for prepare_data / training scripts
  data/dataset_report.txt  data report (for the write-up and figures)
Leak prevention: links that duplicate the provided url_train.csv, or whose reduced text matches any val_split row, are removed.
"""
from __future__ import annotations

import argparse
import glob
import io
from contextlib import redirect_stdout
from urllib.parse import urlparse, urlunparse

import pandas as pd

from common import ROOT  # noqa: F401  (also adds src/ to sys.path)
from textnorm import label_from_url, reduce_url, reduced_words, section_of

DATA = ROOT / "data"


def canon(url: str) -> str:
    """Normalize to https://www.<host>/<path>, dropping query/fragment/trailing slash, for deduplication."""
    p = urlparse(str(url).strip())
    host = p.netloc.lower()
    if host in ("foxnews.com", "nbcnews.com"):
        host = "www." + host
    return urlunparse(("https", host, p.path.rstrip("/"), "", "", ""))


def load_raw() -> pd.DataFrame:
    frames = []
    fox_files = sorted(glob.glob(str(DATA / "raw" / "fox" / "*.csv")))
    if fox_files:
        f = pd.concat([pd.read_csv(x, dtype=str) for x in fox_files], ignore_index=True)
        f["month"] = f["lastmod"].fillna("").str[:7]
        frames.append(f[["url", "month"]])
    nbc_files = sorted(glob.glob(str(DATA / "raw" / "nbc" / "*.csv")) + glob.glob(str(DATA / "raw" / "nbc_video" / "*.csv")))
    if nbc_files:
        n = pd.concat([pd.read_csv(x, dtype=str) for x in nbc_files], ignore_index=True)
        n["month"] = n["year"] + "-" + n["month"].str.zfill(2)
        frames.append(n[["url", "month"]])
    if not frames:
        raise SystemExit("No data under data/raw/ yet; run fox_sitemap.py / nbc_archive.py first")
    return pd.concat(frames, ignore_index=True)


def describe(df: pd.DataFrame, name: str) -> None:
    print(f"\n===== {name}: {len(df)} rows =====")
    print(df["label"].value_counts().to_string())
    print("\nWords after reduction (mean / median):")
    print(df.groupby("label")["n_words"].agg(["mean", "median"]).round(2).to_string())
    print("\nTop 12 sections per source:")
    for lab, g in df.groupby("label"):
        top = g["section"].value_counts(normalize=True).head(12).round(3)
        print(f"  {lab}: " + ", ".join(f"{k}={v}" for k, v in top.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--balance", choices=["month", "total", "none"], default="month")
    ap.add_argument("--min-words", type=int, default=2, help="drop samples with fewer words than this after reduction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-sections", nargs="*", default=["live-news"],
                    help="sections exempt from the time window and monthly balancing; all rows kept (scarce sections such as Fox live-news)")
    args = ap.parse_args()

    raw = load_raw()
    n_raw = len(raw)
    raw["url"] = raw["url"].map(canon)
    raw["label"] = raw["url"].map(label_from_url)
    raw = raw[raw["url"].map(lambda u: urlparse(u).netloc in ("www.foxnews.com", "www.nbcnews.com"))]
    raw = raw.drop_duplicates("url")
    n_dedup = len(raw)
    raw["section"] = raw["url"].map(section_of)
    keep = raw["section"].isin(args.keep_sections)
    raw = raw[keep | ((raw["month"] >= args.start) & (raw["month"] <= args.end))]
    n_window = len(raw)

    # Leak prevention
    official = pd.read_csv(DATA / "url_train.csv")["url"].map(canon)
    val_text = set(pd.read_csv(DATA / "val_split.csv")["url"].map(reduce_url))
    raw = raw[~raw["url"].isin(set(official))]
    raw["reduced"] = raw["url"].map(reduce_url)
    raw = raw[~raw["reduced"].isin(val_text)]
    n_noleak = len(raw)

    raw["n_words"] = raw["url"].map(lambda u: len(reduced_words(u)))
    raw = raw[raw["n_words"] >= args.min_words]
    # Keep one row per identical (reduced text, label); drop texts that appear under both labels (unlearnable noise)
    conflict = raw.groupby("reduced")["label"].nunique()
    raw = raw[~raw["reduced"].isin(conflict[conflict > 1].index)].drop_duplicates("reduced")
    n_clean = len(raw)

    kept = raw[raw["section"].isin(args.keep_sections)]
    raw = raw[~raw["section"].isin(args.keep_sections)]
    if args.balance == "month":
        parts = []
        for _, g in raw.groupby("month"):
            k = g["label"].value_counts().min() if g["label"].nunique() == 2 else 0
            parts += [x.sample(k, random_state=args.seed) for _, x in g.groupby("label")] if k else []
        bal = pd.concat(parts) if parts else raw.iloc[:0]
    elif args.balance == "total":
        k = raw["label"].value_counts().min()
        bal = pd.concat([x.sample(k, random_state=args.seed) for _, x in raw.groupby("label")])
    else:
        bal = raw
    bal = pd.concat([bal, kept]).assign(source="scraped").sort_values(["month", "label"])

    cols = ["url", "label", "source", "month", "section", "reduced", "n_words"]
    bal[cols].to_csv(DATA / "scraped_clean.csv", index=False)
    train_split = pd.read_csv(DATA / "train_split.csv")["url"]
    pd.DataFrame({"url": pd.concat([train_split, bal["url"]], ignore_index=True)}).to_csv(
        DATA / "combined_train.csv", index=False
    )

    off = pd.read_csv(DATA / "url_train.csv")
    off["label"] = off["url"].map(label_from_url)
    off["n_words"] = off["url"].map(lambda u: len(reduced_words(u)))
    off["section"] = off["url"].map(section_of)

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("Cleaning funnel:")
        print(f"  raw {n_raw} → dedup {n_dedup} → time window {args.start}~{args.end}: {n_window}"
              f" → minus overlap with provided/val {n_noleak} → words≥{args.min_words} and no conflicts {n_clean}"
              f" → balanced({args.balance}) {len(bal) - len(kept)} + scarce sections kept in full {len(kept)} ({', '.join(args.keep_sections)}) = {len(bal)}")
        print(f"combined_train.csv = train_split {len(train_split)} + scraped {len(bal)} = {len(train_split) + len(bal)}")
        describe(off, "Provided url_train.csv (reference distribution)")
        describe(bal, "Scraped data (after balancing)")
        print("\nSamples per month (after balancing):")
        print(bal.pivot_table(index="month", columns="label", values="url", aggfunc="count").fillna(0).astype(int).to_string())
    report = buf.getvalue()
    print(report)
    (DATA / "dataset_report.txt").write_text(report)


if __name__ == "__main__":
    main()
