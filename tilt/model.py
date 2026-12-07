"""An antisymmetric clause-favorability model.

score(clause, X, Y) = w . (phi(clause as seen by X) - phi(clause as seen by Y))

phi maps the clause to hashed n-grams after replacing the two party names with the
placeholder tokens PARTY and OTHER. Seen "by Y", the placeholders are swapped.

Consequences, by construction rather than by training:
  * score(c, X, Y) == -score(c, Y, X)        (asking about the other side flips the sign)
  * a clause that reads the same with the parties swapped scores exactly 0
  * party *names* can't leak into the model: "Vendor" and "Tenant" are both just PARTY
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass

import numpy as np
from scipy import sparse

DIM = 1 << 18
_TOKEN = re.compile(r"[a-z]+|'s|\$?\d+|%")


def canonical_tokens(text: str, party: str, other: str) -> list[str]:
    # longest name first, so "Sub-Licensee" isn't half-replaced by "Licensee"
    for name, tag in sorted([(party, " PARTY "), (other, " OTHER ")], key=lambda x: -len(x[0])):
        text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", tag, text, flags=re.I)
    t = text
    toks = []
    for w in re.findall(r"PARTY|OTHER|[A-Za-z]+|'s|\$?\d+|%", t):
        if w in ("PARTY", "OTHER"):
            toks.append(w)
        elif w[0].isdigit() or w[0] == "$":
            toks.append("<num>")
        else:
            toks.append(w.lower())
    return toks


def swap(tokens: list[str]) -> list[str]:
    return ["OTHER" if t == "PARTY" else "PARTY" if t == "OTHER" else t for t in tokens]


def ngrams(tokens: list[str], n_max: int = 3) -> list[str]:
    out = []
    padded = ["<s>"] + tokens + ["</s>"]
    for n in range(1, n_max + 1):
        for i in range(len(padded) - n + 1):
            out.append(" ".join(padded[i:i + n]))
    return out


def _h(gram: str) -> int:
    return zlib.crc32(gram.encode()) % DIM


def phi(tokens: list[str]) -> dict[int, float]:
    v: dict[int, float] = {}
    for g in ngrams(tokens):
        k = _h(g)
        v[k] = v.get(k, 0.0) + 1.0
    return v


def diff_vector(text: str, party: str, other: str) -> dict[int, float]:
    toks = canonical_tokens(text, party, other)
    a, b = phi(toks), phi(swap(toks))
    d = {k: a.get(k, 0.0) - b.get(k, 0.0) for k in set(a) | set(b)}
    norm = np.sqrt(sum(x * x for x in d.values())) or 1.0
    return {k: x / norm for k, x in d.items() if x != 0.0}


def to_matrix(rows: list[dict[int, float]]) -> sparse.csr_matrix:
    data, idx, ptr = [], [], [0]
    for r in rows:
        idx.extend(r.keys())
        data.extend(r.values())
        ptr.append(len(idx))
    return sparse.csr_matrix((np.array(data, dtype=np.float64), np.array(idx, dtype=np.int64),
                              np.array(ptr)), shape=(len(rows), DIM))


LABELS = {1: "favors {party}", 0: "balanced", -1: "favors {other}"}


@dataclass
class TiltModel:
    w: np.ndarray
    threshold: float = 0.35

    # ------------------------------------------------------------- training
    @classmethod
    def train(cls, examples: list[tuple[str, str, str, int]], epochs: int = 30, lr: float = 0.5,
              l2: float = 1e-5, batch: int = 64, seed: int = 0, verbose: bool = False) -> "TiltModel":
        """Minimises squared error between tanh(score) and the label in {-1, 0, +1} with
        mini-batch Adam on the sparse difference vectors."""
        X = to_matrix([diff_vector(t, p, o) for t, p, o, _ in examples])
        y = np.array([lab for *_, lab in examples], dtype=np.float64)
        w = np.zeros(DIM)
        m = np.zeros(DIM)
        v = np.zeros(DIM)
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            order = rng.permutation(len(y))
            for s in range(0, len(y), batch):
                ix = order[s:s + batch]
                Xb, yb = X[ix], y[ix]
                pred = np.tanh(Xb @ w)
                g_out = (pred - yb) * (1 - pred ** 2)
                grad = Xb.T @ g_out / len(ix) + l2 * w
                step += 1
                m = b1 * m + (1 - b1) * grad
                v = b2 * v + (1 - b2) * grad ** 2
                w -= lr * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps) * 0.01
            if verbose:
                loss = float(np.mean((np.tanh(X @ w) - y) ** 2))
                print(f"epoch {ep + 1:>3}  mse {loss:.4f}")
        return cls(w)

    # ------------------------------------------------------------ inference
    def score(self, text: str, party: str, other: str) -> float:
        d = diff_vector(text, party, other)
        return float(np.tanh(sum(self.w[k] * x for k, x in d.items())))

    def classify(self, text: str, party: str, other: str) -> int:
        s = self.score(text, party, other)
        return 1 if s > self.threshold else -1 if s < -self.threshold else 0

    def explain(self, text: str, party: str, other: str, k: int = 5) -> list[tuple[str, float]]:
        """The n-grams that push the score hardest, in the party's own words."""
        toks = canonical_tokens(text, party, other)
        contrib: dict[str, float] = {}
        for g in set(ngrams(toks)):
            c = self.w[_h(g)] - self.w[_h(" ".join(swap(g.split())))]
            if abs(c) > 1e-9:
                pretty = g.replace("PARTY", party).replace("OTHER", other)
                contrib[pretty] = c
        return sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:k]

    # ---------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        nz = np.nonzero(self.w)[0]
        np.savez_compressed(path, idx=nz, val=self.w[nz], threshold=self.threshold)

    @classmethod
    def load(cls, path: str) -> "TiltModel":
        d = np.load(path)
        w = np.zeros(DIM)
        w[d["idx"]] = d["val"]
        return cls(w, float(d["threshold"]))


def evaluate(model: TiltModel, examples: list[tuple[str, str, str, int]]) -> dict:
    preds = [model.classify(t, p, o) for t, p, o, _ in examples]
    gold = [lab for *_, lab in examples]
    acc = sum(a == b for a, b in zip(preds, gold)) / max(1, len(gold))
    # directional errors (says X-favoring when it favors Y) are the dangerous ones
    flips = sum(a * b == -1 for a, b in zip(preds, gold))
    confusion = {f"{g}->{p}": 0 for g in (-1, 0, 1) for p in (-1, 0, 1)}
    for g, p in zip(gold, preds):
        confusion[f"{g}->{p}"] += 1
    return {"n": len(gold), "accuracy": round(acc, 3), "direction_flips": flips, "confusion": confusion}
