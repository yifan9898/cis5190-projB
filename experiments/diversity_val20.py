"""
Check whether our model adds diversity to the team's three-model ensemble (EvelynGao233/519).

Run from the team repo root (needs three "honest" weights: TF-IDF / fastText / DistilBERT trained with val20 removed):
  python diversity_val20.py --ours ours_val20_probs.csv \
      --linear experiments/tmp.pt --nn submission_nn/model.pt --bert submission_bert/model.pt

ours_val20_probs.csv: our model's P(NBC) on val20, trained with every val20 headline removed (honest).
Output: each model's accuracy, pairwise "error overlap", accuracy of the 3-model vs 4-model ensemble,
and a paired test (McNemar) on the 959 links to judge whether the gain exceeds noise.
"""
import argparse
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_weights(model, path):
    sd = torch.load(path, map_location="cpu")
    own = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", required=True)
    ap.add_argument("--linear", required=True)
    ap.add_argument("--nn", required=True)
    ap.add_argument("--bert", required=True)
    a = ap.parse_args()

    pre = load_module("pre", ROOT / "submission/preprocess.py")
    val = ROOT / "data/splits/val20.csv"
    X, y = pre.prepare_data(str(val))
    y = (np.array(y) == "NBC").astype(int)
    urls = pd.read_csv(val).url.tolist()
    ours = pd.read_csv(a.ours).set_index("url").p_ours
    assert len(urls) == len(X)

    P = {}
    m = load_weights(load_module("lin", ROOT / "submission/model.py").Model(), a.linear)
    P["tfidf"] = torch.sigmoid(m.logits(X)).numpy()
    m = load_weights(load_module("nnm", ROOT / "submission_nn/model.py").Model(), a.nn)
    P["fasttext"] = m.proba_nbc(X)
    m = load_weights(load_module("bert", ROOT / "submission_bert/model.py").Model(), a.bert)
    with torch.no_grad():
        P["bert"] = np.concatenate([torch.softmax(m.forward(X[i:i + 64]), -1)[:, 1].numpy()
                                    for i in range(0, len(X), 64)])
    P["ours"] = ours.reindex(urls).values
    pd.DataFrame({"url": urls, "y": y, **P}).to_csv("val20_member_probs.csv", index=False)

    err = {k: (v > 0.5) != y for k, v in P.items()}
    print("Single-model val20 accuracy:")
    for k in P:
        print(f"  {k:9s} {1 - err[k].mean():.4f}")
    print("\nError overlap (share of A's errors that B also gets wrong; lower = more complementary):")
    for x1, x2 in itertools.permutations(P, 2):
        print(f"  when {x1:9s} is wrong, {x2:9s} is also wrong: {(err[x1] & err[x2]).sum() / max(err[x1].sum(), 1):.3f}")

    def ens(keys):
        return np.mean([P[k] for k in keys], axis=0) > 0.5

    base = ens(["tfidf", "fasttext", "bert"])
    new = ens(["tfidf", "fasttext", "bert", "ours"])
    swap = ens(["ours", "fasttext", "bert"])
    for name, pred in [("3 models (current submission)", base), ("4 models (+ours)", new), ("ours replaces tfidf", swap)]:
        print(f"\n{name}: {(pred == y).mean():.4f}")
    # McNemar: only the links where the two ensembles disagree
    b = int(((base == y) & (new != y)).sum())
    c = int(((base != y) & (new == y)).sum())
    print(f"\n3→4 models: fixes {c}, breaks {b} (net {c - b:+d})")
    if b + c:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        print(f"McNemar χ²={chi2:.2f} (>3.84 means p<0.05)")


if __name__ == "__main__":
    main()
