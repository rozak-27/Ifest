"""Pairwise discriminator for multi-title groups.

A multi-title group is one article with two candidate titles, exactly one of
which is true. Deciding *which* is far easier than judging each in isolation,
and synthetic pairs (true title vs. a corruption of it) train it directly -
the relative framing makes the generator's imperfect realism much less harmful.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import toks, low, NEGATORS, STOP

_PREP = {}

def _prep(matcher, content, cw):
    """cache the per-article prefix index / embedding block across pair calls"""
    k = id(content) if isinstance(content, str) else None
    key = content
    if key in _PREP:
        return _PREP[key]
    v = matcher._prep(cw)
    if len(_PREP) > 40000:
        _PREP.clear()
    _PREP[key] = v
    return v

def diff_feats(tA, tB, content, idf, DEF, ent, matcher=None):
    a = [w.lower() for w in toks(tA)]; b = [w.lower() for w in toks(tB)]
    cw = [w.lower() for w in toks(content)]; cs = set(cw); L = max(len(cw), 1)
    sa, sb = set(a), set(b)
    ua = [w for w in sa - sb if w not in STOP]
    ub = [w for w in sb - sa if w not in STOP]
    f = {}
    if matcher is not None:
        cset, pref, emb_c = _prep(matcher, content, cw)
        tri = {}
        sup_of = lambda w: matcher.support(w, cw, cset, pref, tri, emb_c)
    else:
        sup_of = lambda w: 1.0 if w in cs else 0.0
    for nm, u in (("A", ua), ("B", ub)):
        f[f"d_n{nm}"] = len(u)
        # abbreviation-aware support, not raw containment
        sup = [sup_of(w) for w in u]
        f[f"d_sup{nm}"] = float(np.mean(sup)) if u else 1.0
        f[f"d_supmin{nm}"] = float(np.min(sup)) if u else 1.0
        f[f"d_nunsup{nm}"] = float(sum(s < 0.5 for s in sup))
        f[f"d_unsupidf{nm}"] = float(max([idf.get(w, DEF) for w, s in zip(u, sup) if s < 0.5], default=0.0))
        pres = [w for w in u if w in cs]
        f[f"d_pres{nm}"] = len(pres) / max(len(u), 1) if u else 1.0
        f[f"d_idfmiss{nm}"] = max([idf.get(w, DEF) for w in u if w not in cs], default=0.0)
        f[f"d_idfpres{nm}"] = max([idf.get(w, DEF) for w in pres], default=0.0)
        pos = [cw.index(w) / L for w in pres]
        f[f"d_firstpos{nm}"] = min(pos) if pos else 1.0
        f[f"d_lead{nm}"] = np.mean([w in set(cw[:60]) for w in u]) if u else 1.0
        f[f"d_ent{nm}"] = sum(w in ent for w in u)
        f[f"d_neg{nm}"] = sum(w in NEGATORS for w in u)
        f[f"d_cnt{nm}"] = np.mean([cw.count(w) for w in u]) if u else 0.0
    for k in ["n", "pres", "idfmiss", "idfpres", "firstpos", "lead", "ent", "neg", "cnt",
              "sup", "supmin", "nunsup", "unsupidf"]:
        f[f"d_{k}_delta"] = f[f"d_{k}A"] - f[f"d_{k}B"]
    return f

def make_pairs(fA, fB, dfeat):
    """model input: both feature vectors plus their difference"""
    D = pd.DataFrame(dfeat).reset_index(drop=True)
    A = fA.reset_index(drop=True).add_prefix("A_")
    B = fB.reset_index(drop=True).add_prefix("B_")
    Dl = (fA.reset_index(drop=True).values - fB.reset_index(drop=True).values)
    Dl = pd.DataFrame(Dl, columns=[f"D_{c}" for c in fA.columns])
    return pd.concat([A, B, Dl, D], axis=1).astype(np.float32)


def flip_diff(features):
    """Reverse a comparison, preserving agreement with diff_feats(B, A).

    Side-specific values change names; signed A-minus-B differences change sign.
    """
    out = {}
    for key, value in features.items():
        if key.endswith("_delta"):
            out[key] = -value
        elif key.endswith("A"):
            out[key[:-1] + "B"] = value
        elif key.endswith("B"):
            out[key[:-1] + "A"] = value
        else:
            out[key] = value
    return out
