"""Retrieval-based grounding test.

A quarter of the negatives are headlines lifted from a topically NEIGHBOURING
article, and an entity swap often makes a headline fit some other article better
than its own. Both are invisible to any feature that looks only at the (title,
article) pair in isolation.

This module scores the headline against its OWN article and against its k nearest
articles in the corpus, then asks a comparative question: does this headline sit
better on a neighbour than where it was filed? The margin between the two is a
grounding statistic that needs no labels beyond the scorer's own training.
"""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from common import load, build_idf
from feats import featurize
from struct2 import Struct
import feats2

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--k', type=int, default=5); A = ap.parse_args()

tr, te = load(); ntr, nte = len(tr), len(te); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
lex = pickle.load(open('artifacts/lex.pkl','rb')); ent = lex['ent']
idf, DEF = build_idf(list(tr.content)+list(te.content))
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
               pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
AB = pd.concat([pd.read_parquet('artifacts/A_train.parquet'),
                pd.read_parquet('artifacts/A_test.parquet')], ignore_index=True)
SEM = pd.concat([S, AB], axis=1)
NN = np.load('artifacts/nn_docs.npy')

# neighbours from a DIFFERENT article (never the row's own content group)
K = A.k
nbr = np.full((len(ALL), K), -1, np.int32)
for i in range(len(ALL)):
    g = st.gi[i]; out = []
    for d in NN[i]:
        if st.gi[d] != g:
            out.append(d)
        if len(out) == K:
            break
    nbr[i, :len(out)] = out
valid = nbr[:, 0] >= 0
print(f'baris dengan tetangga sah: {valid.mean():.2%}', flush=True)

# features for (headline of i, article of neighbour j)
t0 = time.time()
rows_i, rows_j = [], []
for i in range(len(ALL)):
    for c in range(K):
        j = nbr[i, c]
        if j >= 0:
            rows_i.append(i); rows_j.append(j)
rows_i = np.array(rows_i); rows_j = np.array(rows_j)
ti = [ALL.title[i] for i in rows_i]; cj = [ALL.content[j] for j in rows_j]
X_cross = pd.concat([featurize(ti, cj, lex, idf, DEF),
                     feats2.build(ti, cj, ent, lex['vi'], lex['E'], idf, DEF)], axis=1)[SEM.columns]
print(f'fitur silang {X_cross.shape} ({time.time()-t0:.0f}s)', flush=True)

grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(SEM.iloc[:ntr], y, grp))

def fit(Xt, yt):
    m = lgb.LGBMClassifier(n_estimators=900, learning_rate=.04, num_leaves=63,
                           min_child_samples=25, subsample=.8, subsample_freq=1,
                           colsample_bytree=.8, reg_lambda=1., random_state=42, verbose=-1)
    m.fit(Xt, yt); return m

own = np.zeros(len(ALL)); cross = np.zeros(len(rows_i))
for a, b in splits:                       # fold-safe scorer for train rows
    m = fit(SEM.iloc[a], y[a])
    own[b] = m.predict_proba(SEM.iloc[b])[:, 1]
    sel = np.where(np.isin(rows_i, b))[0]
    if len(sel):
        cross[sel] = m.predict_proba(X_cross.iloc[sel])[:, 1]
m_full = fit(SEM.iloc[:ntr], y)
te_idx = np.arange(ntr, len(ALL))
own[ntr:] = m_full.predict_proba(SEM.iloc[ntr:])[:, 1]
sel = np.where(rows_i >= ntr)[0]
cross[sel] = m_full.predict_proba(X_cross.iloc[sel])[:, 1]

agg = pd.DataFrame({'i': rows_i, 's': cross}).groupby('i')['s']
F = pd.DataFrame({
    'rt_own': own,
    'rt_max': agg.max().reindex(range(len(ALL))).fillna(0.0).values,
    'rt_mean': agg.mean().reindex(range(len(ALL))).fillna(0.0).values,
    'rt_n': agg.size().reindex(range(len(ALL))).fillna(0).values,
}).astype(np.float32)
F['rt_margin'] = (F.rt_own - F.rt_max).astype(np.float32)          # < 0 => fits a neighbour better
F['rt_margin_mean'] = (F.rt_own - F.rt_mean).astype(np.float32)
F['rt_rank'] = pd.DataFrame({'i': rows_i, 's': cross}).groupby('i')['s'].apply(
    lambda s: 0.0).reindex(range(len(ALL))).fillna(0).values
rank = np.zeros(len(ALL), np.float32)
for i, g in pd.DataFrame({'i': rows_i, 's': cross}).groupby('i'):
    rank[i] = float((g.s.values > own[i]).sum())
F['rt_rank'] = rank
F.iloc[:ntr].reset_index(drop=True).to_parquet('artifacts/RT_train.parquet')
F.iloc[ntr:].reset_index(drop=True).to_parquet('artifacts/RT_test.parquet')

G = st.build(np.r_[np.ones(ntr,bool), np.zeros(nte,bool)], np.r_[y, np.full(nte,-1)])
BK = G.s_bucket.values[:ntr]; sing = BK == 0
print('\nAUC fitur retrieval (kelompok tunggal | seluruh latih):')
for c in F.columns:
    a1 = roc_auc_score(y[sing], F[c].values[:ntr][sing]); a2 = roc_auc_score(y, F[c].values[:ntr])
    print(f'  {c:16s} {max(a1,1-a1):.4f} | {max(a2,1-a2):.4f}')
