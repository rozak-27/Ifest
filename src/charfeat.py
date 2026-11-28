"""Character-level provenance features.

The corrupted rows were re-emitted by a text pipeline that collapsed runs of
whitespace and stripped punctuation / non-ASCII. Untouched (positive) rows keep
those marks. These features describe the *provenance* of the strings, not their
meaning, so they are kept separate from the semantic features in feats.py.
"""
import re, numpy as np, pandas as pd

PUNCT = re.compile(r"[^\w\s]")
NONASCII = re.compile(r"[^\x00-\x7F]")

def char_feats(titles, contents):
    t = pd.Series(list(titles), dtype="string").fillna("")
    c = pd.Series(list(contents), dtype="string").fillna("")
    F = {}
    for nm, s in (("t", t), ("c", c)):
        F[f"dbl_{nm}"]    = s.str.contains("  ").astype("float32")
        F[f"ndbl_{nm}"]   = s.str.count("  ").astype("float32")
        F[f"dbl3_{nm}"]   = s.str.contains("   ").astype("float32")
        F[f"punct_{nm}"]  = s.str.contains(PUNCT).astype("float32")
        F[f"npunct_{nm}"] = s.str.count(PUNCT).astype("float32")
        F[f"na_{nm}"]     = s.str.contains(NONASCII).astype("float32")
        F[f"nna_{nm}"]    = s.str.count(NONASCII).astype("float32")
        F[f"len_{nm}"]    = s.str.len().astype("float32")
        F[f"upper_{nm}"]  = (s.str.count(r"[A-Z]") / s.str.len().clip(lower=1)).astype("float32")
        F[f"digit_{nm}"]  = (s.str.count(r"\d") / s.str.len().clip(lower=1)).astype("float32")
        for ch, key in [("-", "dash"), ('"', "dq"), ("'", "sq"), ("(", "par"), (":", "col"),
                        (",", "com"), (".", "dot"), ("%", "pct"), ("/", "sl")]:
            F[f"{key}_{nm}"] = s.str.count(re.escape(ch)).astype("float32")
        # words per space-run: a collapsed string has exactly single spaces
        F[f"sp_{nm}"] = s.str.count(" ").astype("float32")
    F["dbl_any"]   = ((F["dbl_t"] + F["dbl_c"]) > 0).astype("float32")
    F["clean_all"] = ((F["dbl_t"] + F["dbl_c"] + F["punct_t"] + F["punct_c"]
                       + F["na_t"] + F["na_c"]) == 0).astype("float32")
    return pd.DataFrame(F).astype(np.float32)
