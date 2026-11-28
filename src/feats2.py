"""Abbreviation-robust alignment.

Indonesian headlines contract phrases into prefix blends (Korsel <- Korea
Selatan, Gubri <- Gubernur Riau, Nataru <- Natal Tahun Baru) and acronyms, so a
title token being literally absent from the article does NOT mean the article
fails to support it. Scoring each title token by its BEST available support -
exact, prefix-blend, acronym, character-trigram or embedding - separates a real
entity swap from a mere abbreviation, which plain containment cannot do.
"""
import numpy as np
from collections import defaultdict
from common import toks, STOP, NEGATORS

def _tri(s):
    s = f"  {s} "
    return {s[i:i+3] for i in range(len(s) - 2)}

class Matcher:
    def __init__(self, ent, vi, E, idf, DEF):
        self.ent, self.vi, self.E, self.idf, self.DEF = ent, vi, E, idf, DEF

    def support(self, w, cw, cset, pref, tri_cache, emb_c):
        """best evidence in [0,1] that the article supports title token w"""
        if w in cset:
            return 1.0
        best = 0.0
        # 1) prefix blend: korsel -> korea selatan (parts need not be adjacent)
        for k in range(2, len(w) - 1):
            a, b = w[:k], w[k:]
            ia = pref.get(a[:3] if len(a) >= 3 else a)
            if not ia:
                continue
            for p in ia:
                if not cw[p].startswith(a):
                    continue
                for q in range(p + 1, min(p + 5, len(cw))):
                    if cw[q].startswith(b):
                        return 0.97
        # 2) acronym: initials of consecutive tokens
        if 2 <= len(w) <= 6:
            L = len(w)
            for p in range(max(0, len(cw) - 1)):
                if p + L <= len(cw) and all(cw[p + t][:1] == w[t] for t in range(L)):
                    return 0.95
        # 3) character trigram similarity against tokens sharing a prefix
        tw = _tri(w)
        cand = pref.get(w[:3], []) if len(w) >= 3 else []
        for p in cand[:40]:
            c = cw[p]
            if c not in tri_cache:
                tri_cache[c] = _tri(c)
            tc = tri_cache[c]
            j = len(tw & tc) / max(len(tw | tc), 1)
            if j > best:
                best = j
        # 4) distributional similarity from the from-scratch embeddings
        if w in self.vi and emb_c is not None and len(emb_c):
            v = self.E[self.vi[w]]
            best = max(best, float((emb_c @ v).max()))
        return best

    def _prep(self, cw):
        cset = set(cw)
        pref = defaultdict(list)
        for i, c in enumerate(cw):
            for size in {min(2, len(c)), min(3, len(c))}:
                pref[c[:size]].append(i)
        ci = [self.vi[w] for w in cset if w in self.vi]
        return cset, pref, (self.E[ci] if ci else None)

    def row(self, title, content):
        tw = [w.lower() for w in toks(title)]
        cw = [w.lower() for w in toks(content)]
        cset, pref, emb_c = self._prep(cw)
        lw = cw[:70]
        lset, lpref, emb_l = self._prep(lw)
        tri_cache = {}
        key = [w for w in tw if w not in STOP and len(w) > 1]
        sup, idfs, lsup = [], [], []
        for w in key:
            sup.append(self.support(w, cw, cset, pref, tri_cache, emb_c))
            lsup.append(self.support(w, lw, lset, lpref, tri_cache, emb_l))
            idfs.append(self.idf.get(w, self.DEF))
        f = {}
        if not sup:
            for k in ["a_min", "a_p25", "a_mean", "a_wmin", "a_nlow", "a_nlow2",
                      "a_missidf", "a_entmin", "a_entlow", "a_negmiss",
                      "a_lmin", "a_lmean", "a_lentmin", "a_lnlow", "a_lgap",
                      "r_first", "r_min", "r_mean", "r_top2", "r_nlow", "r_wmin"]:
                f[k] = 0.0
            return f
        sup = np.array(sup); idfs = np.array(idfs); lsup = np.array(lsup)
        f["a_min"] = float(sup.min())
        f["a_p25"] = float(np.percentile(sup, 25))
        f["a_mean"] = float(sup.mean())
        # IDF-weighted weakest link: a rare token left unsupported is the real signal
        f["a_wmin"] = float((sup * (1.0 / (1.0 + idfs))).min())
        f["a_nlow"] = float((sup < 0.5).sum())
        f["a_nlow2"] = float((sup < 0.8).sum())
        f["a_missidf"] = float(idfs[sup < 0.5].max()) if (sup < 0.5).any() else 0.0
        ent_m = np.array([w in self.ent for w in key])
        f["a_entmin"] = float(sup[ent_m].min()) if ent_m.any() else 1.0
        f["a_entlow"] = float((sup[ent_m] < 0.5).sum()) if ent_m.any() else 0.0
        neg_m = np.array([w in NEGATORS for w in key])
        f["a_negmiss"] = float(sup[neg_m].min()) if neg_m.any() else 1.0
        # REVERSE direction: the article's own main subject must survive in the
        # title. An entity swap silently removes it, which title->content
        # containment cannot see.
        tset_l = set(tw)
        tpref = defaultdict(list)
        for i, c in enumerate(tw):
            for size in {min(2, len(c)), min(3, len(c))}:
                tpref[c[:size]].append(i)
        tci = [self.vi[w] for w in tset_l if w in self.vi]
        emb_t = self.E[tci] if tci else None
        cent, seen_e = [], set()
        for p_, x in enumerate(cw[:120]):
            if x in self.ent and x not in STOP and x not in seen_e and len(x) > 1:
                seen_e.add(x); cent.append(x)
        cent = cent[:6]
        if cent:
            rs = [self.support(x, tw, tset_l, tpref, tri_cache, emb_t) for x in cent]
            rs = np.array(rs)
            f["r_first"] = float(rs[0])
            f["r_min"] = float(rs.min())
            f["r_mean"] = float(rs.mean())
            f["r_top2"] = float(rs[:2].mean())
            f["r_nlow"] = float((rs < 0.5).sum())
            rw = np.array([self.idf.get(x, self.DEF) for x in cent])
            f["r_wmin"] = float((rs * (1.0 / (1.0 + rw))).min())
        else:
            f["r_first"] = f["r_min"] = f["r_mean"] = f["r_top2"] = f["r_wmin"] = 1.0
            f["r_nlow"] = 0.0
        # a genuine headline is grounded in the article's LEAD, not its tail
        f["a_lmin"] = float(lsup.min())
        f["a_lmean"] = float(lsup.mean())
        f["a_lentmin"] = float(lsup[ent_m].min()) if ent_m.any() else 1.0
        f["a_lnlow"] = float((lsup < 0.5).sum())
        f["a_lgap"] = float((sup - lsup).mean())
        return f

def build(titles, contents, ent, vi, E, idf, DEF):
    import pandas as pd
    m = Matcher(ent, vi, E, idf, DEF)
    return pd.DataFrame([m.row(t, c) for t, c in zip(titles, contents)]).astype(np.float32)
