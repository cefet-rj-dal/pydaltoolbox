"""Quality / R-parity guards for pattern mining (step 0.23.x).

Paired against R arules on the identical transactions (see
``develop/parity/patterns_apriori.{py,R}``).

- Frequent itemsets and their supports are IDENTICAL to R arules.
- Single-item-consequent rules match R arules exactly (support/confidence/lift).
- The only difference is that mlxtend additionally emits multi-item-consequent rules
  (e.g. {butter} => {bread, milk}), which arules::apriori does not generate by default
  -- a documented structural property of the backend, not a bug. We assert every extra
  rule has |consequent| > 1.

PrefixSpan (sequences) and DARA were validated identical to cSPADE and to the
paper/R in earlier work; those live in test_pattern_prefixspan.py / test_pattern_dara.py.
"""
import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

from pydaltoolbox import PatApriori

warnings.filterwarnings("ignore")

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "patterns_ref.json"
pytestmark = pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/patterns_apriori.R")


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


def _basket():
    return pd.DataFrame(
        {
            "milk": [1, 1, 0, 1, 1],
            "bread": [1, 1, 1, 1, 0],
            "butter": [0, 1, 0, 1, 1],
            "beer": [0, 0, 1, 0, 0],
        }
    )


def test_apriori_itemsets_match_arules():
    ref = _load()
    miner = PatApriori(target="frequent itemsets", supp=0.4, minlen=1, maxlen=3).fit(_basket())
    found = {
        frozenset(s): round(float(sup), 3)
        for s, sup in zip(miner.discover(_basket())["itemsets"], miner.discover(_basket())["support"])
    }
    expected = {frozenset(it["items"]): round(float(it["support"]), 3) for it in ref["itemsets"]}
    assert found == expected


def test_apriori_single_consequent_rules_match_arules():
    ref = _load()
    r_rules = {
        (tuple(sorted(r["lhs"])), tuple(sorted(r["rhs"]))): (r["support"], r["confidence"], r["lift"])
        for r in ref["rules"]
    }
    rules = PatApriori(target="rules", supp=0.4, conf=0.6, minlen=2).fit(_basket()).discover(_basket())
    seen = {}
    extra_multi = 0
    for _, r in rules.iterrows():
        lhs, rhs = tuple(sorted(r["antecedents"])), tuple(sorted(r["consequents"]))
        if len(rhs) == 1:
            seen[(lhs, rhs)] = (
                round(float(r["support"]), 3),
                round(float(r["confidence"]), 3),
                round(float(r["lift"]), 3),
            )
        else:
            extra_multi += 1  # mlxtend-only multi-consequent rule

    # every single-consequent rule matches arules (tolerant on rounding)
    assert set(seen) == set(r_rules)
    for key, (s, c, lift) in r_rules.items():
        gs, gc, gl = seen[key]
        assert gs == pytest.approx(s, abs=1e-3)
        assert gc == pytest.approx(c, abs=1e-3)
        assert gl == pytest.approx(lift, abs=1e-3)

    # the only divergence from arules is multi-item consequents (documented, not a bug)
    assert extra_multi >= 1
