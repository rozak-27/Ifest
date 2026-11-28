"""Corruptor v2 - calibrated against the measured statistics of the real negatives:
   * swapped-in entity appears in the content 39.7% of the time (role confusion, not absence)
   * swapped-out entity appears in the content 93.4% of the time
   * replacements are type-consistent (Jabar->Jateng, AS->China) => embedding neighbours
   * 'foreign' titles come from topically RELATED articles, not random ones
   * deletions/insertions are almost always negation words (tak/belum/jangan/tidak/bukan)
"""
import numpy as np, random
from collections import Counter
from common import toks, NEGATORS, STOP

class Corruptor2:
    def __init__(self, titles, contents, ent, vocab, vi, E, nn_idx, freq, seed=42):
        self.rng = random.Random(seed)
        self.titles = list(titles); self.contents = list(contents)
        self.ent = ent; self.vocab = vocab; self.vi = vi; self.E = E
        self.nn = nn_idx                      # [n_docs, k] topically similar article ids
        self.freq = freq                      # corpus token frequency
        self._nnc = {}
        pool = Counter()
        for t in self.titles:
            for ph in self.ent_spans(toks(t)):
                pool[ph] += 1
        self.pool = list(pool); self.pw = np.array([pool[p] for p in self.pool], float)
        self.pw /= self.pw.sum(); self.cw = np.cumsum(self.pw)

    def is_ent(self, w):
        return w.lower() in self.ent

    def ent_spans(self, w):
        out, i = [], 0
        while i < len(w):
            if self.is_ent(w[i]) and w[i].lower() not in STOP:
                j = i + 1
                while j < len(w) and j - i < 2 and self.is_ent(w[j]):
                    j += 1
                out.append(" ".join(w[i:j])); i = j
            else:
                i += 1
        return out

    def ent_span_idx(self, w):
        out, i = [], 0
        while i < len(w):
            if self.is_ent(w[i]) and w[i].lower() not in STOP:
                j = i + 1
                while j < len(w) and j - i < 2 and self.is_ent(w[j]):
                    j += 1
                out.append((i, j)); i = j
            else:
                i += 1
        return out

    def neighbours(self, phrase, k=60, minfreq=8):
        """type-consistent, reasonably FREQUENT replacements (real swaps are common entities)"""
        if phrase in self._nnc:
            return self._nnc[phrase]
        ws = [w for w in phrase.lower().split() if w in self.vi]
        if not ws:
            self._nnc[phrase] = []; return []
        v = self.E[[self.vi[w] for w in ws]].mean(0)
        v /= (np.linalg.norm(v) + 1e-9)
        s = self.E @ v
        idx = np.argpartition(-s, 400)[:400]; idx = idx[np.argsort(-s[idx])]
        c = []
        for i in idx:
            w = self.vocab[i]
            if w in self.ent and w not in phrase.lower() and self.freq.get(w, 0) >= minfreq:
                c.append(w)
            if len(c) >= k:
                break
        self._nnc[phrase] = c; return c

    # ---------------- operators ----------------
    def op_replace(self, title, content, doc_id=None):
        w = toks(title); sp = self.ent_span_idx(w)
        if not sp:
            return None
        # organizers edit early (subject) positions more often
        wt = np.array([1.0 / (1.0 + 3.0 * (a / max(len(w), 1))) for a, _ in sp])
        i, j = sp[self.rng.choices(range(len(sp)), weights=wt)[0]]
        old = " ".join(w[i:j]); oldl = old.lower()
        tset = {x.lower() for x in w}
        cent = [x.lower() for x in toks(content)
                if self.is_ent(x) and x.lower() not in tset and x.lower() not in STOP]
        nb = self.neighbours(old)
        r = self.rng.random(); new = None
        # 40% -> an entity that IS in the article but plays a different role (hardest, matches real)
        if r < 0.40 and cent:
            cnt = Counter(cent)
            if nb:
                shared = [x for x in cnt if x in set(nb)]
                if shared and self.rng.random() < 0.6:
                    new = self.rng.choice(shared)
            if new is None:
                ks = list(cnt); ws_ = np.array([cnt[x] for x in ks], float)
                new = ks[int(np.searchsorted(np.cumsum(ws_ / ws_.sum()), self.rng.random()))]
        # 45% -> type-consistent frequent neighbour
        if new is None and nb and r < 0.85:
            new = self.rng.choice(nb[:30])
        # remainder -> frequency-weighted entity from the title pool
        if new is None:
            for _ in range(10):
                p = self.pool[int(np.searchsorted(self.cw, self.rng.random()))]
                if p.lower() != oldl:
                    new = p; break
        if new is None:
            return None
        nw = new.split()
        if old[:1].isupper():
            nw = [x.capitalize() for x in nw]
        return " ".join(w[:i] + nw + w[j:])

    def op_negdel(self, title, content, doc_id=None):
        w = toks(title); p = [i for i, t in enumerate(w) if t.lower() in NEGATORS]
        if not p:
            return None
        i = self.rng.choice(p)
        return " ".join(w[:i] + w[i + 1:])

    def op_neginsert(self, title, content, doc_id=None):
        w = toks(title)
        if any(t.lower() in NEGATORS for t in w) or len(w) < 5:
            return None
        c = [i for i in range(1, len(w) - 1)
             if not self.is_ent(w[i]) and w[i].lower() not in STOP]
        if not c:
            return None
        i = self.rng.choice(c)
        return " ".join(w[:i] + ["tak"] + w[i:])

    def op_foreign(self, title, content, doc_id=None):
        """title of a TOPICALLY RELATED article - same event space, different specifics"""
        if doc_id is not None and self.nn is not None:
            cand = [d for d in self.nn[doc_id] if d != doc_id]
            self.rng.shuffle(cand)
            for d in cand[:12]:
                if self.titles[d] != title:
                    return self.titles[d]
        for _ in range(6):
            t = self.rng.choice(self.titles)
            if t != title:
                return t
        return None

    def op_multi(self, title, content, doc_id=None):
        w = toks(title); sp = self.ent_spans(w)
        if len(sp) >= 2 and self.rng.random() < 0.55:      # role swap: same bag of words
            a, b = self.rng.sample(sp, 2)
            s = " ".join(w).replace(a, "\x00", 1).replace(b, a, 1).replace("\x00", b, 1)
            if s != " ".join(w):
                return s
        t = self.op_replace(title, content, doc_id)
        return (self.op_replace(t, content, doc_id) or t) if t else None

    def gen(self, title, content, op, doc_id=None):
        r = getattr(self, "op_" + op)(title, content, doc_id)
        return r if (r and r.strip() and r != title) else None
