"""Type-aware contextual slot contradiction detection.

Presence-based features ask "does this title token appear in the article?".
That question cannot see the dominant corruption: the article discusses the
SAME slot but fills it with a DIFFERENT entity of the SAME type
(`PPKM Garut` vs. article's `PPKM ... Ciamis`; `DPRD Sintang` vs `DPRD Ketapang`).

For each entity in the title we locate its surrounding anchors in the article,
collect the entities the article actually places in that neighbourhood, and ask
whether the title's entity is among them. If it is not, the from-scratch
distributional embeddings tell us whether the competing filler is the SAME TYPE
(Garut/Ciamis are both regencies) - which is precisely the corruption signature,
and is far stronger evidence than mere absence.
"""
import numpy as np
from collections import defaultdict
from common import toks, STOP, NEGATORS


class SlotChecker:
    def __init__(self, ent, vi, E, idf, DEF, win=5, ctx=3):
        self.ent, self.vi, self.E, self.idf, self.DEF = ent, vi, E, idf, DEF
        self.win, self.ctx = win, ctx

    def _sim(self, a, b):
        if a not in self.vi or b not in self.vi:
            return 0.0
        return float(self.E[self.vi[a]] @ self.E[self.vi[b]])

    def row(self, title, content):
        tw = [w.lower() for w in toks(title)]
        cw = [w.lower() for w in toks(content)]
        cset = set(cw)
        pos = defaultdict(list)
        for i, w in enumerate(cw):
            pos[w].append(i)

        contra_sim, contra_idf, supported, n_slots = [], [], 0, 0
        best_pair = None
        for i, w in enumerate(tw):
            if w not in self.ent or w in STOP or len(w) < 2:
                continue
            # anchors: nearby title tokens that the article actually contains
            anchors = []
            for j in range(max(0, i - self.ctx), min(len(tw), i + self.ctx + 1)):
                if j == i:
                    continue
                a = tw[j]
                if a in STOP or len(a) < 3 or a not in pos:
                    continue
                anchors.append(a)
            if not anchors:
                continue
            fillers = set()
            for a in anchors:
                for p in pos[a][:40]:
                    for q in range(max(0, p - self.win), min(len(cw), p + self.win + 1)):
                        x = cw[q]
                        if x in self.ent and x not in STOP and len(x) > 1 and x != a:
                            fillers.add(x)
            if not fillers:
                continue
            n_slots += 1
            if w in fillers or w in cset:
                supported += 1
                continue
            # the article fills this slot, but with something else
            sims = [(self._sim(w, f), f) for f in fillers]
            s, f = max(sims) if sims else (0.0, None)
            contra_sim.append(s)
            contra_idf.append(self.idf.get(w, self.DEF))
            if best_pair is None or s > best_pair[0]:
                best_pair = (s, w, f)

        f = {}
        f["sl_nslot"] = float(n_slots)
        f["sl_nsup"] = float(supported)
        f["sl_ncontra"] = float(len(contra_sim))
        f["sl_frac_contra"] = len(contra_sim) / max(n_slots, 1)
        f["sl_maxsim"] = float(max(contra_sim)) if contra_sim else 0.0
        f["sl_meansim"] = float(np.mean(contra_sim)) if contra_sim else 0.0
        f["sl_maxidf"] = float(max(contra_idf)) if contra_idf else 0.0
        # the decisive combination: a contradicted slot whose competing filler is
        # the same TYPE as the title's entity
        f["sl_typed"] = float(max((s for s in contra_sim if s > 0.45), default=0.0))
        f["sl_n_typed"] = float(sum(1 for s in contra_sim if s > 0.45))
        f["sl_score"] = float(max((s * self.idf.get(w_, self.DEF)
                                   for s, w_ in zip(contra_sim, [None] * len(contra_sim))), default=0.0)) \
            if False else float(np.dot(contra_sim, contra_idf) if contra_sim else 0.0)
        return f


def build(titles, contents, ent, vi, E, idf, DEF):
    import pandas as pd
    sc = SlotChecker(ent, vi, E, idf, DEF)
    return pd.DataFrame([sc.row(t, c) for t, c in zip(titles, contents)]).astype(np.float32)
