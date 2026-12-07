"""
Submission model.py: hashed word 1-2-gram + char 2-5-gram TF-IDF + slug-shape meta features → linear classifier, all inside one torch nn.Module.

Design rationale
- The backend only loads model.pt as a state_dict, so sklearn objects cannot be pickled.
- Hashing instead of a vocabulary: feature id = crc32("w:" + gram) % NUM_BUCKETS, so no strings are stored and ids are deterministic across platforms.
- idf is stored as a buffer; the linear layer is EmbeddingBag(mode='sum', per_sample_weights=tf-idf values),
  equivalent to sparse vector · weight matrix and fast on CPU.
- Training is done in sklearn (experiments/train_linear.py) and the coefficients are copied in. Both sides share this feature function.

Input: lowercase space-separated text from preprocess.py. Output: list of 'FoxNews' / 'NBC' strings.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import torch
from torch import nn

NUM_BUCKETS = 2**19
WORD_NGRAMS = (1, 2)
CHAR_NGRAMS = (2, 5)
LABELS = ["FoxNews", "NBC"]  # output class order: index 1 = NBC
META_SCALE = 1.0  # multiplier applied to the meta-feature group (length, first/last word, ...) after L2 normalization


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) % NUM_BUCKETS


def meta_tokens(words: List[str]) -> List[str]:
    """Slug-shape features (+0.9 points in 5-fold CV):
    word count, character length, length of the last word (NBC slugs are often cut at a fixed length, leaving a partial last word), first word, last word,
    and whether a standalone 's' appears (NBC turns apostrophes into '-s-', e.g. trump-s; Fox usually writes trumps)."""
    if not words:
        return ["len=0"]
    text_len = len(" ".join(words))
    toks = [f"len={min(len(words), 25)}", f"charlen={min(text_len // 10, 12)}",
            f"lastlen={min(len(words[-1]), 6)}", "first=" + words[0], "last=" + words[-1]]
    if "s" in words:
        toks.append("tok_s")
    return toks


def raw_features(text: str) -> List[Tuple[Dict[int, float], str]]:
    """Return three groups of (hash id → raw count): word n-grams, char n-grams, meta features. Each group is L2-normalized separately (as in sklearn FeatureUnion)."""
    words = text.lower().split()
    wc: Counter = Counter()
    for n in range(WORD_NGRAMS[0], WORD_NGRAMS[1] + 1):
        for i in range(len(words) - n + 1):
            wc[_h("w:" + " ".join(words[i : i + n]))] += 1
    cc: Counter = Counter()
    for w in words:  # same as sklearn analyzer='char_wb': pad each word with spaces
        p = f" {w} "
        for n in range(CHAR_NGRAMS[0], CHAR_NGRAMS[1] + 1):
            for i in range(len(p) - n + 1):
                cc[_h("c:" + p[i : i + n])] += 1
    mc: Counter = Counter(_h("m:" + t) for t in meta_tokens(words))
    return [(dict(wc), "w"), (dict(cc), "c"), (dict(mc), "m")]


def tfidf_vector(text: str, idf: torch.Tensor | List[float]) -> Tuple[List[int], List[float]]:
    """Word/char groups: sublinear tf (1+log tf) × idf; meta group: raw counts (no idf) × META_SCALE.
    Each group is L2-normalized separately. Hash-colliding features are summed in EmbeddingBag(sum), matching the csr sum at training time."""
    ids: List[int] = []
    vals: List[float] = []
    for counts, kind in raw_features(text):
        if not counts:
            continue
        g_ids = list(counts.keys())
        if kind == "m":
            g_vals = [float(counts[j]) for j in g_ids]
        else:
            g_vals = [(1.0 + math.log(counts[j])) * float(idf[j]) for j in g_ids]
        norm = math.sqrt(sum(v * v for v in g_vals)) or 1.0
        scale = META_SCALE if kind == "m" else 1.0
        ids.extend(g_ids)
        vals.extend(scale * v / norm for v in g_vals)
    return ids, vals


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.EmbeddingBag(NUM_BUCKETS, 2, mode="sum")
        self.bias = nn.Parameter(torch.zeros(2))
        self.register_buffer("idf", torch.ones(NUM_BUCKETS))
        with torch.no_grad():
            self.weight.weight.zero_()

    def logits(self, texts: Iterable[str]) -> torch.Tensor:
        idf = self.idf.tolist()  # convert to a list once to avoid per-element tensor access overhead
        all_ids: List[int] = []
        all_vals: List[float] = []
        offsets: List[int] = []
        for t in texts:
            offsets.append(len(all_ids))
            ids, vals = tfidf_vector(str(t), idf)
            if not ids:  # empty input: use bucket 0 with weight 0 as a placeholder
                ids, vals = [0], [0.0]
            all_ids.extend(ids)
            all_vals.extend(vals)
        out = self.weight(
            torch.tensor(all_ids, dtype=torch.long),
            torch.tensor(offsets, dtype=torch.long),
            per_sample_weights=torch.tensor(all_vals, dtype=torch.float32),
        )
        return out + self.bias

    def forward(self, texts: Iterable[str]) -> torch.Tensor:
        return self.logits(texts)

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        idx = self.logits(list(batch)).argmax(dim=-1).tolist()
        return [LABELS[i] for i in idx]


def get_model() -> Model:
    return Model()
