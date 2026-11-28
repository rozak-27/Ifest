"""Learned headline-entity saliency.

Every feature so far asks whether a title entity is SUPPORTED by the article.
That cannot separate the hardest corruption: an entity that genuinely appears in
the article but only as a bystander (`Kapolda Bali` is in the Koster article -
standing next to the governor, not as its subject).

So we learn the inverse function instead: given an article, which of its entities
would a journalist put in the headline? Supervision is the 12,960 POSITIVE
(article, headline) pairs - entities of the true headline are positive, other
article entities are negative - which is ~100x more signal than the 1,437 labelled
negatives. A title carrying a low-saliency entity is then evidence of a swap.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from collections import defaultdict
from common import toks, STOP

def article_entity_table(content, ent, vi, E, idf, DEF):
    """features describing each entity's role inside its own article"""
    cw = [w.lower() for w in toks(content)]
    L = max(len(cw), 1)
    pos = defaultdict(list)
    for i, w in enumerate(cw):
        if w in ent and w not in STOP and len(w) > 1:
            pos[w].append(i)
    if not pos:
        return [], np.zeros((0, 12), np.float32)
    ents = sorted(pos)
    ci = [vi[w] for w in ents if w in vi]
    cent = E[[vi[w] for w in sorted(set(cw)) if w in vi]].mean(0) if any(w in vi for w in set(cw)) else None
    if cent is not None:
        n = np.linalg.norm(cent) + 1e-9
        cent = cent / n
    firsts = np.array([pos[w][0] for w in ents], float)
    counts = np.array([len(pos[w]) for w in ents], float)
    rows = []
    for k, w in enumerate(ents):
        p = pos[w]
        rows.append([
            p[0] / L,                                   # posisi kemunculan pertama
            len(p),                                     # frekuensi
            len(p) / max(counts.sum(), 1),              # pangsa frekuensi
            float(np.mean(p)) / L,
            float(np.std(p)) / L if len(p) > 1 else 0.0,
            sum(1 for x in p if x < 40) / max(len(p), 1),   # pemusatan di lead
            float(p[0] < 25),                           # muncul di kalimat pembuka
            idf.get(w, DEF),
            float((firsts < p[0]).sum()) / max(len(ents), 1),   # peringkat kemunculan
            float((counts > len(p)).sum()) / max(len(ents), 1), # peringkat frekuensi
            float(len(ents)),
            float(E[vi[w]] @ cent) if (cent is not None and w in vi) else 0.0,
        ])
    return ents, np.asarray(rows, np.float32)

COLS = ["sa_firstpos", "sa_count", "sa_share", "sa_meanpos", "sa_stdpos", "sa_leadfrac",
        "sa_opening", "sa_idf", "sa_rank_first", "sa_rank_count", "sa_nents", "sa_cos"]

def build_training(rows_idx, titles, contents, ent, vi, E, idf, DEF, neg_per_pos=6, seed=42):
    rng = np.random.default_rng(seed)
    X, yy = [], []
    for i in rows_idx:
        ents, F = article_entity_table(contents[i], ent, vi, E, idf, DEF)
        if not ents:
            continue
        tset = {w.lower() for w in toks(titles[i])}
        lab = np.array([1 if e in tset else 0 for e in ents])
        pos_i = np.where(lab == 1)[0]
        neg_i = np.where(lab == 0)[0]
        if len(pos_i) == 0:
            continue
        if len(neg_i) > neg_per_pos * len(pos_i):
            neg_i = rng.choice(neg_i, neg_per_pos * len(pos_i), replace=False)
        keep = np.concatenate([pos_i, neg_i])
        X.append(F[keep]); yy.append(lab[keep])
    return np.vstack(X), np.concatenate(yy)

def score_rows(model, titles, contents, ent, vi, E, idf, DEF):
    """per (title, article): how headline-worthy are the title's own entities?"""
    out = []
    for t, c in zip(titles, contents):
        ents, F = article_entity_table(c, ent, vi, E, idf, DEF)
        tw = [w.lower() for w in toks(t)]
        te = [w for w in tw if w in ent and w not in STOP and len(w) > 1]
        if not ents or not te:
            out.append([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]); continue
        s = model.predict_proba(F)[:, 1]
        idx = {e: k for k, e in enumerate(ents)}
        present = [s[idx[e]] for e in te if e in idx]
        best_other = float(np.max(s)) if len(s) else 0.0
        if not present:
            out.append([0.0, 0.0, 0.0, best_other, float(len(te)), 1.0]); continue
        out.append([float(np.min(present)), float(np.mean(present)), float(np.max(present)),
                    best_other, float(len(te) - len(present)),
                    float(best_other - np.min(present))])
    return pd.DataFrame(out, columns=["sal_min", "sal_mean", "sal_max", "sal_bestother",
                                      "sal_nmissing", "sal_gap"]).astype(np.float32)
