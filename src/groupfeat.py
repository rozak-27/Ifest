"""Group / provenance-linkage features.

Rows are linked by normalised content. A row carrying raw-text marks (double
spaces, punctuation, non-ASCII) was never re-emitted by the corruption pipeline
and is therefore an untouched original. Its title is a TRUE title. A clean row
sharing an article with such a row can be checked against that true title.
All evidence here is derived from the text itself - no labels are used - so it
is safe to compute on train and test identically.
"""
import re, difflib
import numpy as np, pandas as pd

def nrm(s):
    s = re.sub(r"[^\x00-\x7F]", " ", str(s))
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()

def _raw_marks(s):
    return s.str.contains("  ") | s.str.contains(r"[^\w\s]") | s.str.contains(r"[^\x00-\x7F]")

def build(all_df):
    """all_df: DataFrame with title/content for train+test concatenated."""
    d = pd.DataFrame(index=all_df.index)
    d["nc"] = all_df.content.map(nrm)
    d["nt"] = all_df.title.map(nrm)
    # strict marker: double space alone is a perfect positive indicator in train
    d["strict_raw"] = (all_df.title.str.contains("  ") | all_df.content.str.contains("  ")).astype(int)
    d["loose_raw"] = (_raw_marks(all_df.title) | _raw_marks(all_df.content)).astype(int)

    true_titles = {}
    for k, s in d[d.strict_raw == 1].groupby("nc"):
        true_titles[k] = set(s.nt)
    gsz = d.groupby("nc").nc.transform("size")

    f = {}
    f["g_size"] = gsz.values.astype(np.float32)
    f["g_strict_raw"] = d.strict_raw.values.astype(np.float32)
    f["g_loose_raw"] = d.loose_raw.values.astype(np.float32)
    has_ev, title_ok, ndist, nalt = [], [], [], []
    for nc, nt in zip(d.nc.values, d.nt.values):
        tt = true_titles.get(nc)
        if not tt:
            has_ev.append(0); title_ok.append(-1); ndist.append(-1.0); nalt.append(0)
            continue
        has_ev.append(1)
        title_ok.append(1 if nt in tt else 0)
        best = max(difflib.SequenceMatcher(a=nt, b=t).ratio() for t in tt)
        ndist.append(best); nalt.append(len(tt))
    f["g_has_ev"] = np.array(has_ev, np.float32)
    f["g_title_ok"] = np.array(title_ok, np.float32)
    f["g_title_sim"] = np.array(ndist, np.float32)
    f["g_n_true"] = np.array(nalt, np.float32)
    # the decisive rule as a single feature: 1 = supported, 0 = contradicted, -1 = unknown
    rule = np.where(f["g_strict_raw"] == 1, 1.0,
                    np.where(f["g_has_ev"] == 1, f["g_title_ok"], -1.0))
    f["g_rule"] = rule.astype(np.float32)
    return pd.DataFrame(f, index=all_df.index).astype(np.float32)
