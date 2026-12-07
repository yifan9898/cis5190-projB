"""
检查我们的模型能不能给队友的三模型集成（EvelynGao233/519）增加多样性。

在队友 repo 的根目录运行（需要三个"诚实"权重：训练时去掉了 val20 的 TF-IDF / fastText / DistilBERT）：
  python diversity_val20.py --ours ours_val20_probs.csv \
      --linear experiments/tmp.pt --nn submission_nn/model.pt --bert submission_bert/model.pt

ours_val20_probs.csv：我们的模型在 val20 上的 P(NBC)，训练时已去掉 val20 的所有标题（诚实）。
输出：每个模型的准确率、两两"错误重合度"、3 模型 vs 4 模型集成的准确率，
以及在 959 条上的配对检验（McNemar），判断提升是否超出噪声。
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
    print("单模型 val20 准确率:")
    for k in P:
        print(f"  {k:9s} {1 - err[k].mean():.4f}")
    print("\n错误重合度（A 错的样本里 B 也错的比例；越低越互补）:")
    for x1, x2 in itertools.permutations(P, 2):
        print(f"  {x1:9s} 错时 {x2:9s} 也错: {(err[x1] & err[x2]).sum() / max(err[x1].sum(), 1):.3f}")

    def ens(keys):
        return np.mean([P[k] for k in keys], axis=0) > 0.5

    base = ens(["tfidf", "fasttext", "bert"])
    new = ens(["tfidf", "fasttext", "bert", "ours"])
    swap = ens(["ours", "fasttext", "bert"])
    for name, pred in [("3 模型（现在提交的）", base), ("4 模型（+ours）", new), ("ours 替换 tfidf", swap)]:
        print(f"\n{name}: {(pred == y).mean():.4f}")
    # McNemar：只看两个集成判断不一致的样本
    b = int(((base == y) & (new != y)).sum())
    c = int(((base != y) & (new == y)).sum())
    print(f"\n3→4 模型：修正 {c} 条，弄错 {b} 条（净 {c - b:+d}）")
    if b + c:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        print(f"McNemar χ²={chi2:.2f}（>3.84 才算 p<0.05 显著）")


if __name__ == "__main__":
    main()
