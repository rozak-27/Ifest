"""Shared utilities: tokenization, entity lexicon, from-scratch embeddings, augmentation."""
import re, math, random, unicodedata
import numpy as np, pandas as pd
from collections import Counter, defaultdict

SEED = 42
NEGATORS = {"tak","tidak","bukan","belum","tanpa","jangan","dilarang","enggan","urung","batal"}
# Indonesian function words - low information for matching
STOP = set("""di ke dari yang dan atau untuk pada dengan dalam ini itu ada akan sudah telah juga
saat karena oleh sebagai adalah para si sang se ya nya kah pun lah bagi hingga sampai serta
agar supaya jika kalau bila ketika setelah sebelum selama antara tentang terhadap kepada
lebih paling sangat masih baru lagi saja hanya bisa dapat harus wajib boleh mau ingin
kata ujar tutur sebut catat soal jadi""".split())

def norm(s):
    return unicodedata.normalize("NFKC", str(s))

def toks(s):
    return norm(s).split()

def low(s):
    return [w.lower() for w in norm(s).split()]

def load(data_dir="data"):
    tr = pd.read_csv(f"{data_dir}/train.csv")
    te = pd.read_csv(f"{data_dir}/test.csv")
    return tr, te


# ---------------- entity lexicon (learned from content capitalization) ----------------
def build_entity_lexicon(contents, min_count=3, cap_ratio=0.55):
    """A token is a proper noun if it is usually capitalized mid-text.
    Content has no punctuation, so any capitalized token at index>0 is evidence."""
    tot, cap = Counter(), Counter()
    for c in contents:
        w = toks(c)
        for i, t in enumerate(w):
            if i == 0 or not t[:1].isalpha():
                continue
            tot[t.lower()] += 1
            if t[:1].isupper():
                cap[t.lower()] += 1
    ent = {w for w, n in tot.items() if n >= min_count and cap[w] / n >= cap_ratio}
    ratio = {w: cap[w] / n for w, n in tot.items() if n >= min_count}
    return ent, ratio, tot


def build_idf(docs):
    df = Counter()
    for d in docs:
        df.update(set(low(d)))
    N = len(docs)
    idf = {w: math.log((N + 1) / (f + 1)) + 1.0 for w, f in df.items()}
    return idf, math.log(N + 1) + 1.0


# ---------------- PPMI + SVD embeddings, trained from scratch on competition text ----
def train_svd_embeddings(docs, dim=200, window=5, min_count=5, seed=SEED):
    from scipy import sparse
    from sklearn.decomposition import TruncatedSVD
    cnt = Counter()
    tokd = [low(d) for d in docs]
    for t in tokd:
        cnt.update(t)
    vocab = [w for w, c in cnt.items() if c >= min_count]
    vi = {w: i for i, w in enumerate(vocab)}
    rows, cols, vals = [], [], []
    co = Counter()
    for t in tokd:
        ids = [vi.get(w, -1) for w in t]
        n = len(ids)
        for i, a in enumerate(ids):
            if a < 0:
                continue
            for j in range(max(0, i - window), min(n, i + window + 1)):
                if j == i:
                    continue
                b = ids[j]
                if b < 0:
                    continue
                co[(a, b)] += 1.0 / abs(i - j)
    for (a, b), v in co.items():
        rows.append(a); cols.append(b); vals.append(v)
    V = len(vocab)
    M = sparse.csr_matrix((vals, (rows, cols)), shape=(V, V))
    # PPMI
    tot = M.sum()
    rs = np.asarray(M.sum(1)).ravel() + 1e-9
    cs = np.asarray(M.sum(0)).ravel() + 1e-9
    M = M.tocoo()
    pmi = np.log((M.data * tot) / (rs[M.row] * cs[M.col]) + 1e-12)
    pmi[pmi < 0] = 0
    P = sparse.csr_matrix((pmi, (M.row, M.col)), shape=(V, V))
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    E = svd.fit_transform(P)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return vocab, vi, E


# ---------------- augmentation: replicate the organizers' corruption operators -------
class Corruptor:
    """Reproduces the negative-generation recipe measured on the 602 paired train groups:
       replace 56% | foreign title 25% | negation-delete 12% | multi 4.5% | negation-insert 3%"""
    OPS = ["replace", "foreign", "negdel", "multi", "neginsert"]
    W    = [0.56,      0.25,      0.118,   0.045,   0.027]

    def __init__(self, titles, entity_set, vocab_idx=None, emb=None, seed=SEED):
        self.rng = random.Random(seed)
        self.titles = list(titles)
        self.ent = entity_set
        self.vi, self.emb = vocab_idx, emb
        # pool of entity phrases seen in titles (1-2 grams that are proper nouns)
        pool = Counter()
        for t in self.titles:
            for ph in self._entity_spans(toks(t)):
                pool[ph] += 1
        self.pool = [p for p, c in pool.items() if c >= 1]
        self.pool_w = np.array([pool[p] for p in self.pool], dtype=float)
        self.pool_w /= self.pool_w.sum()
        self._nn_cache = {}

    def _is_ent(self, w):
        return w.lower() in self.ent

    def _entity_spans(self, w):
        """contiguous 1-2 token proper-noun spans, skipping position 0 bias"""
        out, i = [], 0
        while i < len(w):
            if self._is_ent(w[i]):
                j = i + 1
                while j < len(w) and j - i < 2 and self._is_ent(w[j]):
                    j += 1
                out.append(" ".join(w[i:j])); i = j
            else:
                i += 1
        return out

    def _neighbors(self, phrase, k=40):
        """type-consistent replacement candidates via from-scratch embeddings"""
        if self.emb is None:
            return None
        if phrase in self._nn_cache:
            return self._nn_cache[phrase]
        ws = [w for w in phrase.lower().split() if w in self.vi]
        if not ws:
            return None
        v = self.emb[[self.vi[w] for w in ws]].mean(0)
        v = v / (np.linalg.norm(v) + 1e-9)
        sims = self.emb @ v
        idx = np.argpartition(-sims, k * 3)[: k * 3]
        idx = idx[np.argsort(-sims[idx])]
        cand = []
        for i in idx:
            w = self.ivocab[i]
            if w in self.ent and w not in phrase.lower():
                cand.append(w)
            if len(cand) >= k:
                break
        self._nn_cache[phrase] = cand
        return cand

    def set_ivocab(self, vocab):
        self.ivocab = vocab

    # ---- operators ----
    def op_replace(self, title, content):
        w = toks(title)
        spans = []
        i = 0
        while i < len(w):
            if self._is_ent(w[i]):
                j = i + 1
                while j < len(w) and j - i < 2 and self._is_ent(w[j]):
                    j += 1
                spans.append((i, j)); i = j
            else:
                i += 1
        if not spans:
            return None
        # organizers edit early positions more often
        wts = np.array([1.0 / (1 + 0.9 * (s[0] / max(len(w), 1)) * 4) for s in spans])
        k = self.rng.choices(range(len(spans)), weights=wts)[0]
        i, j = spans[k]
        old = " ".join(w[i:j])
        cand = self._neighbors(old)
        new = None
        if cand and self.rng.random() < 0.75:
            new = self.rng.choice(cand[: 25])
            new = new.capitalize() if old[:1].isupper() else new
        if new is None:
            for _ in range(12):
                p = self.pool[np.searchsorted(np.cumsum(self.pool_w), self.rng.random())]
                if p.lower() != old.lower():
                    new = p; break
        if new is None:
            return None
        return " ".join(w[:i] + new.split() + w[j:])

    def op_negdel(self, title, content):
        w = toks(title)
        pos = [i for i, t in enumerate(w) if t.lower() in NEGATORS]
        if not pos:
            return None
        i = self.rng.choice(pos)
        return " ".join(w[:i] + w[i + 1:])

    def op_neginsert(self, title, content):
        w = toks(title)
        if any(t.lower() in NEGATORS for t in w) or len(w) < 4:
            return None
        # insert before a non-entity, non-stop content word (verb-ish), mid title
        cand = [i for i in range(1, len(w)) if not self._is_ent(w[i])]
        if not cand:
            return None
        i = self.rng.choice(cand)
        return " ".join(w[:i] + ["tak"] + w[i:])

    def op_foreign(self, title, content):
        for _ in range(8):
            t = self.rng.choice(self.titles)
            if t != title:
                return t
        return None

    def op_multi(self, title, content):
        """entity role-swap or two edits"""
        w = toks(title)
        spans = self._entity_spans(w)
        if len(spans) >= 2 and self.rng.random() < 0.5:
            a, b = self.rng.sample(spans, 2)
            s = " ".join(w)
            s = s.replace(a, "\x00", 1).replace(b, a, 1).replace("\x00", b, 1)
            if s != " ".join(w):
                return s
        t = self.op_replace(title, content)
        if t is None:
            return None
        t2 = self.op_replace(t, content)
        return t2 or t

    def corrupt(self, title, content, op=None):
        op = op or self.rng.choices(self.OPS, weights=self.W)[0]
        order = [op] + [o for o in self.OPS if o != op]
        for o in order:
            r = getattr(self, "op_" + o)(title, content)
            if r and r.strip() and r != title:
                return r, o
        return None, None
