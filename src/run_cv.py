import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
import lightgbm as lgb
from common import load
from charfeat import char_feats
from struct2 import Struct, decode_groups

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument('--decode', action='store_true')
ap.add_argument('--seeds', type=int, default=1)
A = ap.parse_args()

tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title', 'content']], te[['title', 'content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
               pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
C = char_feats(ALL.title, ALL.content)
labels_all = np.r_[y, np.full(len(te), -1)]

grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S.iloc[:ntr], y, grp))
oof = np.zeros(ntr)
for fi, (a, b) in enumerate(splits):
    vis = np.zeros(st.n, bool); vis[a] = True
    G = st.build(vis, labels_all)
    X = pd.concat([S, C, G], axis=1)
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63,
                           min_child_samples=20, subsample=.8, subsample_freq=1,
                           colsample_bytree=.8, reg_lambda=1., random_state=42, verbose=-1)
    m.fit(X.iloc[a], y[a])
    oof[b] = m.predict_proba(X.iloc[b])[:, 1]
    print(f'  fold{fi}', flush=True)

def score(p, tag):
    ths = np.arange(.02, .99, .005)
    s = [f1_score(y, (p > t).astype(int), average='macro') for t in ths]
    j = int(np.argmax(s))
    print(f'{tag:28s} AUC={roc_auc_score(y,p):.4f}  macroF1={s[j]:.4f} @thr={ths[j]:.3f}')
    return s[j], ths[j]

score(oof, 'struct GBM')
if A.decode:
    full = np.r_[oof, np.full(len(te), .5)]
    dec = decode_groups(full, st)[:ntr]
    score(dec, 'struct GBM + group decode')
np.save('artifacts/oof_struct.npy', oof)

# per-bucket breakdown
G0 = st.build(np.r_[np.ones(ntr, bool), np.zeros(len(te), bool)], labels_all)
bk = G0.s_bucket.values[:ntr]
names = {0: 'singleton', 1: 'same-title twin', 2: 'multi-title RAW',
         3: 'multi-title clean w/RAW', 4: 'multi-title no-RAW'}
print('\nper-bucket:')
for k, nm in names.items():
    m = bk == k
    if m.sum() == 0: continue
    a = roc_auc_score(y[m], oof[m]) if len(set(y[m])) > 1 else float('nan')
    print(f'  {nm:26s} n={m.sum():5d} negrate={1-y[m].mean():.3f} AUC={a:.4f}')
