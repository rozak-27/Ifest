"""Fuzzy trace of the foreign-headline operator.

A quarter of negatives reuse a headline from a neighbouring article. Exact
normalised matching finds only the unmodified cases; character n-gram similarity
also catches the ones that were lightly edited. A headline that is near-identical
to one filed on a DIFFERENT article is strong evidence it was borrowed.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from common import load
from struct2 import Struct

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr, te = load(); ntr = len(tr)
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())

def topk(M, k=3):
    best = np.zeros((M.shape[0], k), np.float32)
    for s in range(0, M.shape[0], 1000):
        S = (M[s:s+1000] @ M.T).toarray()
        for r in range(S.shape[0]):
            S[r, st.members[st.gi[s+r]]] = -1        # never compare against its own article
        p = np.argpartition(-S, k, axis=1)[:, :k]
        v = np.take_along_axis(S, p, 1)
        best[s:s+1000] = -np.sort(-v, axis=1)
    return best

Mc = normalize(TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2,
                               sublinear_tf=True).fit_transform(st.nt))
Mw = normalize(TfidfVectorizer(analyzer='word', ngram_range=(1,2), min_df=1,
                               sublinear_tf=True).fit_transform(st.nt))
bc, bw = topk(Mc), topk(Mw)
F = pd.DataFrame({
    'ft_char_max': bc[:, 0], 'ft_char_2nd': bc[:, 1], 'ft_char_mean3': bc.mean(1),
    'ft_word_max': bw[:, 0], 'ft_word_mean3': bw.mean(1),
    'ft_char_hi': (bc[:, 0] > 0.95).astype(np.float32),
    'ft_char_hi9': (bc[:, 0] > 0.90).astype(np.float32),
}).astype(np.float32)
F.iloc[:ntr].reset_index(drop=True).to_parquet('artifacts/FT_train.parquet')
F.iloc[ntr:].reset_index(drop=True).to_parquet('artifacts/FT_test.parquet')
from sklearn.metrics import roc_auc_score
y = tr.label.values
G = st.build(np.r_[np.ones(ntr,bool), np.zeros(len(te),bool)], np.r_[y, np.full(len(te),-1)])
cs = (G.s_bucket.values[:ntr] == 0) & (st.raw[:ntr] == 0)
print('AUC (singleton bersih | seluruh latih):')
for c in F.columns:
    a1 = roc_auc_score(y[cs], F[c].values[:ntr][cs]); a2 = roc_auc_score(y, F[c].values[:ntr])
    print(f'  {c:14s} {max(a1,1-a1):.4f} | {max(a2,1-a2):.4f}')
