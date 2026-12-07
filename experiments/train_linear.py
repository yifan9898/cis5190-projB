"""
Train a hashed TF-IDF + linear classifier, export it as a submittable submission/model.pt, and log the results.

Usage (project root, .venv active):
  python experiments/train_linear.py --name tfidf_lr_official
  python experiments/train_linear.py --clf svm --C 0.5 --name tfidf_svm_official
  python experiments/train_linear.py --extra data/scraped_clean.csv --official-weight 20 --section-reweight --name tfidf_lr_rw

Evaluation protocol (same for every experiment):
  - The validation set is fixed to data/val_split.csv (960 provided links; no training data may contain them)
  - Every input goes through reduce_url first (same as the leaderboard)
  - Results are appended to experiments/results.csv (the report's line charts are drawn from it)
At the end the torch model re-predicts the validation set and checks agreement with sklearn, so the export is verified.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import model as M  # noqa: E402
from preprocess import prepare_data  # noqa: E402

RESULTS = ROOT / "experiments" / "results.csv"


def load(paths: list[str]) -> tuple[list[str], np.ndarray, list[str]]:
    """Return (text, label 0=Fox/1=NBC, original url). The url is only used to compute sections for weighting; it never enters the model."""
    X, y, U = [], [], []
    for p in paths:
        fp = str(ROOT / p) if not Path(p).is_absolute() else p
        xs, ys = prepare_data(fp)
        with open(fp, newline="") as f:
            urls = [r[0] for r in csv.reader(f) if r]
        if urls and urls[0].strip().lower() == "url":
            urls = urls[1:]
        assert len(urls) == len(xs), f"{p}: url row count does not match prepare_data output"
        for a, b, u in zip(xs, ys, urls):
            if b:  # training/validation data should all be labelled; drop rows from neither outlet
                X.append(a)
                y.append(1 if b == "NBC" else 0)
                U.append(u)
    return X, np.array(y), U


def section_of(url: str) -> str:
    segs = [s for s in urlparse(url.strip()).path.split("/") if s]
    return segs[0] if len(segs) > 1 else ""


def sample_weights(y_off, u_off, y_ext, u_ext, official_weight: float, section_reweight: bool, eps: float = 0.02):
    """Provided samples get weight official_weight.
    Extra (scraped) samples: with section_reweight, each is weighted by "provided section share / scraped section share" (computed per label),
    so the scraped section mix matches the provided (i.e. test) distribution; sections absent from the provided data get a small eps share.
    The extra samples' weights still sum to their count."""
    w_off = np.full(len(y_off), official_weight, dtype=np.float64)
    w_ext = np.ones(len(y_ext), dtype=np.float64)
    if section_reweight and len(y_ext):
        s_off = np.array([section_of(u) for u in u_off])
        s_ext = np.array([section_of(u) for u in u_ext])
        for lab in (0, 1):
            mo, me = y_off == lab, y_ext == lab
            if not me.any():
                continue
            o = Counter(s_off[mo]); e = Counter(s_ext[me])
            no, ne = sum(o.values()), sum(e.values())
            tgt = {k: o.get(k, 0) / max(no, 1) + eps for k in e}
            z = sum(tgt.values())
            ratio = {k: (tgt[k] / z) / (e[k] / ne) for k in e}
            w_ext[me] = [ratio[k] for k in s_ext[me]]
            w_ext[me] *= me.sum() / w_ext[me].sum()
    return w_off, w_ext


def fit_idf(texts: list[str]) -> np.ndarray:
    df: Counter = Counter()
    for t in texts:
        seen = set()
        for counts, _ in M.raw_features(t):
            seen.update(counts.keys())
        df.update(seen)
    n = len(texts)
    idf = np.full(M.NUM_BUCKETS, math.log((1 + n) / 1) + 1.0, dtype=np.float64)
    for j, d in df.items():
        idf[j] = math.log((1 + n) / (1 + d)) + 1.0  # same as sklearn smooth_idf
    return idf.astype(np.float32)


def vectorize(texts: list[str], idf: np.ndarray) -> csr_matrix:
    idf_list = idf.tolist()
    indptr, indices, data = [0], [], []
    for t in texts:
        ids, vals = M.tfidf_vector(t, idf_list)
        indices.extend(ids)
        data.extend(vals)
        indptr.append(len(indices))
    # Duplicate entries in the same hash bucket are summed in csr, matching EmbeddingBag(sum)
    return csr_matrix((data, indices, indptr), shape=(len(texts), M.NUM_BUCKETS), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["data/train_split.csv"], help="provided (target-distribution) training data")
    ap.add_argument("--extra", nargs="*", default=[], help="extra data such as data/scraped_clean.csv (only the first column, url, is read)")
    ap.add_argument("--official-weight", type=float, default=5.0, help="weight multiplier for provided samples")
    ap.add_argument("--section-reweight", action="store_true", help="reweight extra data by section to match the provided distribution")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="reduced headlines found in these CSVs are removed from provided and extra training data (for honest evaluation, e.g. the team's val20)")
    ap.add_argument("--val", default="data/val_split.csv")
    ap.add_argument("--clf", choices=["lr", "svm"], default="lr")
    ap.add_argument("--C", type=float, default=None, help="default lr=3, svm=0.3 (chosen by 5-fold CV)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="submission/model.pt")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    C = args.C if args.C is not None else (3.0 if args.clf == "lr" else 0.3)
    name = args.name or f"tfidf_{args.clf}_C{C}"

    t0 = time.time()
    Xo, yo, Uo = load(args.train)
    Xe, ye, Ue = load(args.extra) if args.extra else ([], np.array([], dtype=int), [])
    if args.exclude:
        banned: set = set()
        for p in args.exclude:
            banned |= set(load([p])[0])
        keep_o = [i for i, t in enumerate(Xo) if t not in banned]
        keep_e = [i for i, t in enumerate(Xe) if t not in banned]
        print(f"--exclude: removed {len(Xo) - len(keep_o)} provided and {len(Xe) - len(keep_e)} extra headlines that appear in {args.exclude}")
        Xo, yo, Uo = [Xo[i] for i in keep_o], yo[keep_o], [Uo[i] for i in keep_o]
        Xe, ye, Ue = [Xe[i] for i in keep_e], ye[keep_e] if len(ye) else ye, [Ue[i] for i in keep_e]
    wo, we = sample_weights(yo, Uo, ye, Ue, args.official_weight, args.section_reweight)
    Xtr = Xo + Xe
    ytr = np.concatenate([yo, ye]).astype(int)
    wtr = np.concatenate([wo, we])
    Xva, yva, _ = load([args.val])
    print(f"provided {len(Xo)} ×{args.official_weight} | extra {len(Xe)}"
          f"{' (section-reweighted)' if args.section_reweight else ''}")
    # Leak check: validation texts must not appear in the training set
    overlap = len(set(Xva) & set(Xtr))
    print(f"train {len(Xtr)} (NBC {ytr.mean():.1%}) | val {len(Xva)} | val texts duplicated in train: {overlap}")

    idf = fit_idf(Xtr)
    Atr, Ava = vectorize(Xtr, idf), vectorize(Xva, idf)
    print(f"features {time.time() - t0:.1f}s, nonzeros/sample ≈ {Atr.nnz / max(1, Atr.shape[0]):.0f}")

    if args.clf == "lr":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=C, max_iter=5000)
    else:
        from sklearn.svm import LinearSVC
        clf = LinearSVC(C=C)
    clf.fit(Atr, ytr, sample_weight=wtr)
    tr_acc = float((clf.predict(Atr) == ytr).mean())
    sk_pred = clf.predict(Ava)
    va_acc = float((sk_pred == yva).mean())
    se = math.sqrt(va_acc * (1 - va_acc) / len(yva))
    print(f"[{name}] train acc {tr_acc:.4f} | val acc {va_acc:.4f} ± {se:.4f} (1 s.e.) | {time.time() - t0:.1f}s")

    # Export as a torch model: class 1 (NBC) logit = w·x + b, class 0 logit = 0
    import torch
    model = M.Model()
    with torch.no_grad():
        model.weight.weight[:, 1] = torch.from_numpy(clf.coef_[0].astype(np.float32))
        model.bias[1] = float(clf.intercept_[0])
        model.idf.copy_(torch.from_numpy(idf))
    model.eval()
    t1 = time.time()
    torch_pred = []
    for i in range(0, len(Xva), 32):
        torch_pred += model.predict(Xva[i : i + 32])
    torch_pred = np.array([1 if p == "NBC" else 0 for p in torch_pred])
    agree = float((torch_pred == sk_pred).mean())
    print(f"torch export check: agreement with sklearn {agree:.4f}, torch inference {1000 * (time.time() - t1) / len(Xva):.3f} ms/link")
    if agree < 0.995:
        raise SystemExit("Export mismatch! Do not submit this model.pt")

    if not args.no_save:
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out)
        print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB)")

    new = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "name", "clf", "C", "train_files", "extra_files", "official_weight",
                        "section_reweight", "n_train", "train_acc", "val_acc", "val_se"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), name, args.clf, C, "+".join(args.train),
                    "+".join(args.extra), args.official_weight, args.section_reweight,
                    len(Xtr), round(tr_acc, 4), round(va_acc, 4), round(se, 4)])


if __name__ == "__main__":
    main()
