"""Structural features from the dataset's generative process.

Rows are grouped by normalised content (= one source article). Within a group:
  * a row carrying raw-text marks was never re-emitted by the corruption
    pipeline -> its title is TRUE;
  * rows sharing a title are duplicates of the same pairing;
  * a multi-title group is a corruption pair and contains exactly one negative.
Label-aware features take an explicit `visible` mask so they can be recomputed
per CV fold using only training-fold labels (never the evaluated row's own).
"""
import re
import numpy as np, pandas as pd
from collections import defaultdict

def nrm(s):
    s = re.sub(r"[^\x00-\x7F]", " ", str(s))
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()

class Struct:
    def __init__(self, titles, contents):
        self.nc = np.array([nrm(c) for c in contents])
        self.nt = np.array([nrm(t) for t in titles])
        t = pd.Series(list(titles), dtype="string").fillna("")
        c = pd.Series(list(contents), dtype="string").fillna("")
        self.raw = (t.str.contains("  ") | c.str.contains("  ")).values.astype(int)
        self.gi = pd.factorize(self.nc)[0]
        self.n = len(self.nc)
        self.members = defaultdict(list)
        for i, g in enumerate(self.gi):
            self.members[g].append(i)
        self.gsz = np.array([len(self.members[g]) for g in self.gi])
        self.ntit = np.zeros(self.n, int); self.nraw = np.zeros(self.n, int)
        self.same_t = np.zeros(self.n, int)
        for g, mem in self.members.items():
            ts = [self.nt[i] for i in mem]
            u = len(set(ts)); nr = sum(self.raw[i] for i in mem)
            for i in mem:
                self.ntit[i] = u; self.nraw[i] = nr
                self.same_t[i] = ts.count(self.nt[i])
        # a title that also lives on a different article: 'foreign title' evidence
        t2g = defaultdict(set)
        for i in range(self.n):
            t2g[self.nt[i]].add(self.gi[i])
        self.t_elsewhere = np.array([len(t2g[self.nt[i]]) > 1 for i in range(self.n)], int)
        t2raw = defaultdict(int)
        for i in range(self.n):
            if self.raw[i]:
                t2raw[self.nt[i]] += 1
        self.t_else_raw = np.array(
            [1 if (self.t_elsewhere[i] and t2raw[self.nt[i]] > (1 if self.raw[i] else 0)) else 0
             for i in range(self.n)], int)
        # true titles per group, from raw rows only (label-free)
        self.true_t = {g: {self.nt[i] for i in mem if self.raw[i]} for g, mem in self.members.items()}

    def build(self, visible=None, labels=None):
        """visible: bool array (len n) - rows whose label may be used. labels: int array."""
        n = self.n
        f = {}
        f["s_gsz"] = self.gsz.astype(np.float32)
        f["s_ntit"] = self.ntit.astype(np.float32)
        f["s_raw"] = self.raw.astype(np.float32)
        f["s_nraw"] = self.nraw.astype(np.float32)
        f["s_samet"] = self.same_t.astype(np.float32)
        f["s_samet_frac"] = (self.same_t / np.maximum(self.gsz, 1)).astype(np.float32)
        # bucket id matching the measured negative-rate strata
        b = np.zeros(n, np.float32)
        b[(self.gsz == 1)] = 0
        b[(self.gsz >= 2) & (self.ntit == 1)] = 1
        b[(self.gsz >= 2) & (self.ntit >= 2) & (self.raw == 1)] = 2
        b[(self.gsz >= 2) & (self.ntit >= 2) & (self.raw == 0) & (self.nraw > 0)] = 3
        b[(self.gsz >= 2) & (self.ntit >= 2) & (self.nraw == 0)] = 4
        f["s_bucket"] = b
        # does my title match a label-free TRUE title in my group?
        tok = np.full(n, -1.0, np.float32)
        for i in range(n):
            tt = self.true_t[self.gi[i]]
            if tt:
                tok[i] = 1.0 if self.nt[i] in tt else 0.0
        f["s_title_ok"] = tok
        f["s_t_elsewhere"] = self.t_elsewhere.astype(np.float32)
        f["s_t_else_raw"] = self.t_else_raw.astype(np.float32)
        # label-aware propagation (fold-safe)
        pos_same = np.zeros(n, np.float32); neg_same = np.zeros(n, np.float32)
        pos_diff = np.zeros(n, np.float32); neg_diff = np.zeros(n, np.float32)
        if visible is not None and labels is not None:
            for g, mem in self.members.items():
                vis = [i for i in mem if visible[i]]
                if not vis:
                    continue
                for i in mem:
                    for j in vis:
                        if j == i:
                            continue
                        same = self.nt[j] == self.nt[i]
                        if labels[j] == 1:
                            (pos_same if same else pos_diff)[i] += 1
                        elif labels[j] == 0:
                            (neg_same if same else neg_diff)[i] += 1
        f["s_pos_same"] = pos_same; f["s_neg_same"] = neg_same
        f["s_pos_diff"] = pos_diff; f["s_neg_diff"] = neg_diff
        # decisive: a labelled TRUE title elsewhere in my group with a different title => I am corrupted
        f["s_implied"] = np.where(pos_same > 0, 1.0,
                          np.where(neg_same > 0, 0.0,
                           np.where(pos_diff > 0, 0.0, -1.0))).astype(np.float32)
        return pd.DataFrame(f)

def decode_groups(p, st, is_test_mask=None):
    """Enforce 'a multi-title group holds exactly one negative' by flipping the
    lowest-scoring member of each such group to negative."""
    out = p.copy()
    for g, mem in st.members.items():
        if st.ntit[mem[0]] < 2:
            continue
        # one negative per distinct-title group; the raw row can never be it
        cand = [i for i in mem if not st.raw[i]]
        if len(cand) < 2:
            continue
        lo = min(cand, key=lambda i: p[i])
        out[lo] = min(out[lo], 0.01)
    return out
