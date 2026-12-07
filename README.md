# tilt

**Which side does this clause favor?** A small model you train on your own laptop
in seconds, with no API, no GPU and no downloaded dataset.

```
$ python -m tilt doc examples/msa.txt --party Customer --other Provider
-0.93  .#########|..........  Customer shall pay each invoice within 30 days, and late amounts bear interest ...
-0.96  ##########|..........  Provider may modify the fees at any time in its sole discretion.
+0.00  ..........|..........  Either party may terminate this Agreement upon 60 days' written notice.
-0.99  ##########|..........  In no event shall Provider's aggregate liability exceed the fees paid ...
+0.98  ..........|##########  Customer may terminate this Agreement immediately if Provider breaches any provision.

Overall balance -0.35  (1 clauses favor Customer, 5 favor Provider, 5 balanced)
```

## The untested idea: make fairness a property of the architecture

A favorability classifier has an obvious failure mode: it learns that "Landlord" clauses
are bad for tenants instead of learning what the words *do*. tilt rules that out by construction:

```
score(clause, X, Y) = w · ( φ(clause as X sees it) − φ(clause as Y sees it) )
```

Party names become the placeholders `PARTY` / `OTHER`, and φ is hashed 1-3-grams. Seeing
the clause "as Y" just swaps the placeholders. That gives three guarantees with **zero
training data** behind them:

1. **Exact antisymmetry**: `score(c, X, Y) == -score(c, Y, X)`. The model can't say a clause favors both sides.
2. **Symmetric text scores exactly 0**: "Either party may terminate..." is balanced because it *cannot* be otherwise.
3. **No name bias**: "Vendor", "Tenant" and "A" are indistinguishable to the model.

It also means you only write training examples for one direction. The swap gives the
mirror image for free.

## Honest evaluation

Training data is synthetic: 47 hand-written clause templates in 11 families (termination,
liability, indemnity...) with random wording choices, parties and numbers. So the eval is designed
to show how far that gets you, not to flatter it:

| Test | Accuracy |
|---|---|
| Fresh samples from the training templates | 1.00 (it memorizes the grammar, as expected) |
| **30 hand-written clauses in wording the generator never produces** (`data/handwritten_eval.tsv`) | **0.83**, with 2 direction flips |
| **Leave-one-family-out**: e.g. never see an indemnity clause, then score indemnity clauses | **0.53** mean (0.26-0.79) |

Read the last row as: tilt recognizes *patterns of power* (`may ... at any time`,
`without X's consent`, `shall not exceed`) that it has seen in some form, but it does not
understand a clause type it was never shown. Its misses are informative. It reads
"Host's total responsibility... shall be limited" as favoring the Guest, because its
liability training only said "liability", never "responsibility". More template families
mean better coverage; `python -m tilt eval --families` reruns the table.

## Usage

```bash
pip install numpy scipy
python -m tilt score "Licensee may not assign this Agreement without Licensor's prior written consent." --party Licensee --other Licensor
python -m tilt doc examples/msa.txt --party Customer --other Provider
python -m tilt train          # ~10 s; overwrites tilt/model.npz
python -m tilt eval --families
python -m unittest -v
```

`score` also prints the n-grams that pushed the score hardest, so you can see *why*.

*Not legal advice. A score is a pattern match, not an opinion on enforceability.*
