"""tilt CLI.

  python -m tilt score "Vendor may terminate at any time." --party Vendor --other Customer
  python -m tilt doc examples/msa.txt --party Vendor --other Customer
  python -m tilt train                # retrain the shipped model
  python -m tilt eval                 # in-distribution, held-out families, handwritten set
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

from .data import families, generate
from .model import LABELS, TiltModel, evaluate

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "model.npz"
HANDWRITTEN = ROOT.parent / "data" / "handwritten_eval.tsv"


def load_handwritten() -> list[tuple[str, str, str, int]]:
    rows = csv.reader(HANDWRITTEN.open(encoding="utf-8"), delimiter="\t")
    return [(r[3], r[1], r[2], int(r[0])) for r in rows if r and not r[0].startswith("#")]


def meter(s: float, width: int = 21) -> str:
    mid = width // 2
    pos = round(mid + s * mid)
    return "".join("|" if i == mid else ("#" if (mid <= i <= pos or pos <= i <= mid) else ".") for i in range(width))


def cmd_train(a) -> int:
    m = TiltModel.train(generate(a.n, seed=a.seed), epochs=a.epochs, verbose=True)
    m.save(a.model)
    print(f"saved {a.model}")
    return 0


def cmd_eval(a) -> int:
    m = TiltModel.load(a.model)
    print("in-distribution (fresh samples, seen templates):", evaluate(m, generate(1000, seed=12345))["accuracy"])
    hand = evaluate(m, load_handwritten())
    print(f"handwritten set ({hand['n']} clauses, unseen wording): accuracy {hand['accuracy']}, "
          f"direction flips {hand['direction_flips']}")
    if a.families:
        print("\nleave-one-family-out (retrains once per family; slow):")
        fams = families()
        accs = []
        for f in fams:
            mf = TiltModel.train(generate(4000, seed=1, families=set(fams) - {f}))
            e = evaluate(mf, generate(300, seed=2, families={f}))
            accs.append(e["accuracy"])
            print(f"  {f:<12} {e['accuracy']:.3f}  flips {e['direction_flips']}")
        print(f"  mean         {sum(accs) / len(accs):.3f}")
    return 0


def cmd_score(a) -> int:
    m = TiltModel.load(a.model)
    s = m.score(a.clause, a.party, a.other)
    label = LABELS[m.classify(a.clause, a.party, a.other)].format(party=a.party, other=a.other)
    print(f"{a.other:>12} {meter(s)} {a.party}   score {s:+.2f}  -> {label}")
    for gram, c in m.explain(a.clause, a.party, a.other):
        print(f"    {c:+.3f}  {gram!r}")
    return 0


def split_clauses(text: str) -> list[str]:
    parts = re.split(r"(?<=[.;])\s+(?=[A-Z0-9(])|\n\s*\n", text)
    return [re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s+)?", "", p).strip() for p in parts if len(p.split()) >= 4]


def cmd_doc(a) -> int:
    m = TiltModel.load(a.model)
    clauses = split_clauses(Path(a.file).read_text(encoding="utf-8"))
    scored = [(m.score(c, a.party, a.other), c) for c in clauses]
    print(f"{'score':>6}  {a.other} <-> {a.party}")
    for s, c in scored:
        print(f"{s:+.2f}  {meter(s)}  {c[:90]}")
    total = sum(s for s, _ in scored)
    lean = sum(s > m.threshold for s, _ in scored), sum(s < -m.threshold for s, _ in scored)
    print(f"\nOverall balance {total / max(1, len(scored)):+.2f}  "
          f"({lean[0]} clauses favor {a.party}, {lean[1]} favor {a.other}, "
          f"{len(scored) - sum(lean)} balanced)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tilt", description="Which party does this clause favor?")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("-n", type=int, default=6000)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--seed", type=int, default=1)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--families", action="store_true", help="also run leave-one-family-out")
    e.set_defaults(fn=cmd_eval)
    s = sub.add_parser("score")
    s.add_argument("clause")
    s.add_argument("--party", required=True)
    s.add_argument("--other", required=True)
    s.set_defaults(fn=cmd_score)
    d = sub.add_parser("doc")
    d.add_argument("file")
    d.add_argument("--party", required=True)
    d.add_argument("--other", required=True)
    d.set_defaults(fn=cmd_doc)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
