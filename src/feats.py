"""Alignment-based features. Aggregate overlap is blind to the corruption operators,
so everything here is localized: best-matching content window, weakest-link tokens,
entity presence/position, and negation polarity within the aligned span."""
import numpy as np, math, re
from bisect import bisect_left
from collections import defaultdict
from common import low, toks, NEGATORS, STOP

NUMRE = re.compile(r"^[\d][\d.,]*$")

def _pos_index(cw):
    d = defaultdict(list)
    for i, w in enumerate(cw):
        d[w].append(i)
    return d

def _cov_in(spans, s, e):
    """count of title tokens having an occurrence in [s,e)"""
    n = 0
    for p in spans:
        i = bisect_left(p, s)
        if i < len(p) and p[i] < e:
            n += 1
    return n

def row_feats(title, content, lex, idf, DEF, emb_lookup):
    tw_raw = toks(title); cw_raw = toks(content)
    tw = [w.lower() for w in tw_raw]; cw = [w.lower() for w in cw_raw]
    ent, E, vi = lex["ent"], lex["E"], lex["vi"]
    cset = set(cw); pi = _pos_index(cw); L = max(len(cw), 1)

    # content-bearing title tokens
    key = [(i, w) for i, w in enumerate(tw) if w not in STOP and len(w) > 1]
    kw = [w for _, w in key]
    kidf = np.array([idf.get(w, DEF) for w in kw]) if kw else np.zeros(1)
    present = np.array([w in cset for w in kw]) if kw else np.zeros(1, bool)

    f = {}
    f["n_title"] = len(tw); f["n_content"] = len(cw); f["n_key"] = len(kw)

    # ---- global coverage ----
    f["cov_uni"] = present.mean() if kw else 0.0
    f["cov_idf"] = (kidf * present).sum() / (kidf.sum() + 1e-9) if kw else 0.0
    miss_idf = kidf[~present] if kw and (~present).any() else np.zeros(1)
    f["miss_max_idf"] = float(miss_idf.max()); f["miss_sum_idf"] = float(miss_idf.sum())
    f["n_miss"] = int((~present).sum()) if kw else 0

    tb = set(zip(tw, tw[1:])); cb = set(zip(cw, cw[1:]))
    f["cov_bi"] = len(tb & cb) / max(len(tb), 1)
    tt = set(zip(tw, tw[1:], tw[2:])); ct = set(zip(cw, cw[1:], cw[2:]))
    f["cov_tri"] = len(tt & ct) / max(len(tt), 1)

    # ---- lead bias: true headline entities appear in the first sentences ----
    for Ln in (40, 80, 160):
        ls = set(cw[:Ln])
        f[f"cov_lead{Ln}"] = np.mean([w in ls for w in kw]) if kw else 0.0
        f[f"covidf_lead{Ln}"] = (kidf * np.array([w in ls for w in kw])).sum() / (kidf.sum() + 1e-9) if kw else 0.0

    # ---- best-matching window (localized alignment) ----
    spans = [pi[w] for w in kw if w in pi]
    occ = sorted({p for s in spans for p in s})[:400]
    for W in (25, 50, 100):
        best, bs = 0.0, 0
        if spans and occ:
            for p in occ:
                s = max(0, p - W // 2)
                c = _cov_in(spans, s, s + W)
                if c > best:
                    best, bs = c, s
        f[f"win{W}_cov"] = best / max(len(kw), 1)
        if W == 50:
            win = cw[bs:bs + W]; wset = set(win)
            f["win_miss_idf"] = float(max([idf.get(w, DEF) for w in kw if w not in wset], default=0.0))
            f["win_start_rel"] = bs / L
            # polarity inside the aligned span
            nt = sum(w in NEGATORS for w in tw); nwin = sum(w in NEGATORS for w in win)
            f["neg_title"] = nt; f["neg_win"] = nwin; f["neg_diff"] = nwin - nt
            f["neg_win_only"] = int(nwin > 0 and nt == 0)
            f["neg_title_only"] = int(nt > 0 and nwin == 0)

    # ---- named entities in the title ----
    te = [w for w in tw if w in ent and w not in STOP]
    f["n_ent"] = len(te)
    if te:
        pres_e = np.array([w in cset for w in te])
        f["ent_cov"] = pres_e.mean()
        f["ent_n_miss"] = int((~pres_e).sum())
        f["ent_miss_max_idf"] = float(max([idf.get(w, DEF) for w in te if w not in cset], default=0.0))
        fp = [pi[w][0] / L for w in te if w in pi]
        f["ent_first_min"] = min(fp) if fp else 1.0
        f["ent_first_max"] = max(fp) if fp else 1.0
        f["ent_first_mean"] = float(np.mean(fp)) if fp else 1.0
        f["ent_cnt_mean"] = float(np.mean([len(pi[w]) for w in te if w in pi])) if fp else 0.0
        f["ent_cnt_min"] = float(min([len(pi[w]) for w in te if w in pi])) if fp else 0.0
        f["ent_lead40"] = float(np.mean([w in set(cw[:40]) for w in te]))
    else:
        for k in ["ent_cov","ent_n_miss","ent_miss_max_idf","ent_first_min","ent_first_max",
                  "ent_first_mean","ent_cnt_mean","ent_cnt_min","ent_lead40"]:
            f[k] = 0.0

    # ---- numbers ----
    tn = [w for w in tw if NUMRE.match(w)]; cn = set(w for w in cw if NUMRE.match(w))
    f["n_num"] = len(tn); f["num_miss"] = sum(w not in cn for w in tn)

    # ---- lowercase-negator artifact (the insert operator injects lowercase "tak") ----
    f["lc_neg_mid"] = int(any(w in NEGATORS and w == w.lower() and i > 0
                              for i, w in enumerate(tw_raw)))

    # ---- soft semantic alignment: weakest link over from-scratch embeddings ----
    ti = [vi[w] for w in kw if w in vi]
    ci = [vi[w] for w in set(cw) if w in vi]
    if ti and ci:
        A = E[ti]; B = E[ci]
        S = A @ B.T
        mx = S.max(1)
        f["semi_min"] = float(mx.min()); f["semi_mean"] = float(mx.mean())
        f["semi_p25"] = float(np.percentile(mx, 25))
        f["cos_mean"] = float(A.mean(0) @ B.mean(0) /
                              ((np.linalg.norm(A.mean(0)) + 1e-9) * (np.linalg.norm(B.mean(0)) + 1e-9)))
        # weakest link restricted to entities
        tei = [vi[w] for w in te if w in vi]
        if tei:
            m2 = (E[tei] @ B.T).max(1)
            f["semi_ent_min"] = float(m2.min()); f["semi_ent_mean"] = float(m2.mean())
        else:
            f["semi_ent_min"] = f["semi_ent_mean"] = 1.0
    else:
        f["semi_min"] = f["semi_mean"] = f["semi_p25"] = f["cos_mean"] = 0.0
        f["semi_ent_min"] = f["semi_ent_mean"] = 1.0

    # ---- order consistency (catches role swaps) ----
    fo = [pi[w][0] for w in kw if w in pi]
    if len(fo) > 2:
        r = np.argsort(np.argsort(fo))
        f["order_tau"] = float(np.corrcoef(r, np.arange(len(fo)))[0, 1]) if len(set(fo)) > 1 else 0.0
        f["order_spread"] = float((max(fo) - min(fo)) / L)
    else:
        f["order_tau"] = 0.0; f["order_spread"] = 0.0
    return f


def featurize(titles, contents, lex, idf, DEF, log_every=5000):
    rows = []
    for i, (t, c) in enumerate(zip(titles, contents)):
        rows.append(row_feats(t, c, lex, idf, DEF, None))
    import pandas as pd
    return pd.DataFrame(rows).astype(np.float32)
