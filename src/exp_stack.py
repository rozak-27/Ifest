"""Synthetic negatives hurt when mixed into the training rows (distribution shift).
Route them through a stacked score instead: a model trained purely on
real-positive vs synthetic-negative, whose output becomes one feature the main
model is free to discount."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, f1_score
import lightgbm as lgb
from common import load
from charfeat import char_feats
from struct2 import Struct

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'), pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
AB = pd.concat([pd.read_parquet('artifacts/A_train.parquet'), pd.read_parquet('artifacts/A_test.parquet')], ignore_index=True)
C = char_feats(ALL.title, ALL.content)
R = pd.concat([pd.read_parquet('artifacts/R_train.parquet'), pd.read_parquet('artifacts/R_test.parquet')], ignore_index=True)
aug = pd.read_parquet('artifacts/aug3.parquet')
Sa = pd.read_parquet('artifacts/X_aug3.parquet'); ABa = pd.read_parquet('artifacts/A_aug3.parquet')
SEM = pd.concat([S, AB], axis=1)                    # semantics only - no provenance
SEMa = pd.concat([Sa, ABa], axis=1)[SEM.columns]
labels_all = np.r_[y, np.full(len(te), -1)]
grp = st.gi[:ntr]; ga = aug.src.map(lambda i: grp[i]).values
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S.iloc[:ntr], y, grp))
BK = st.build(np.r_[np.ones(ntr,bool), np.zeros(len(te),bool)], labels_all).s_bucket.values[:ntr]
decided = np.array([st.raw[i] == 1 or bool(st.true_t[st.gi[i]]) for i in range(ntr)])
und = ~decided

# ---- stacked synthetic score, fold-safe ----
stack = np.zeros(st.n)
for a, b in splits:
    ga_ = set(grp[a].tolist())
    sel = np.where(np.isin(ga, list(ga_)))[0]
    pos = a[y[a] == 1]
    XT = pd.concat([SEM.iloc[pos], SEMa.iloc[sel]], ignore_index=True)
    yT = np.r_[np.ones(len(pos)), np.zeros(len(sel))]
    m = lgb.LGBMClassifier(n_estimators=800, learning_rate=.04, num_leaves=63, min_child_samples=30,
                           subsample=.8, subsample_freq=1, colsample_bytree=.7, random_state=42, verbose=-1)
    m.fit(XT, yT)
    stack[b] = m.predict_proba(SEM.iloc[b])[:, 1]
# test rows: train on everything
sel = np.arange(len(aug)); pos = np.where(y == 1)[0]
m = lgb.LGBMClassifier(n_estimators=800, learning_rate=.04, num_leaves=63, min_child_samples=30,
                       subsample=.8, subsample_freq=1, colsample_bytree=.7, random_state=42, verbose=-1)
m.fit(pd.concat([SEM.iloc[pos], SEMa], ignore_index=True), np.r_[np.ones(len(pos)), np.zeros(len(aug))])
stack[ntr:] = m.predict_proba(SEM.iloc[ntr:])[:, 1]
print(f'stack feature alone: undecidedAUC={roc_auc_score(y[und],stack[:ntr][und]):.4f} '
      f'singletonAUC={roc_auc_score(y[BK==0],stack[:ntr][BK==0]):.4f}')
np.save('artifacts/stack.npy', stack)

ST = pd.DataFrame({'k_syn': stack.astype(np.float32)})
for name, use in [('without stack', False), ('with stack', True)]:
    oof = np.zeros(ntr)
    for a, b in splits:
        vis = np.zeros(st.n, bool); vis[a] = True
        parts = [S, C, R, AB, st.build(vis, labels_all)] + ([ST] if use else [])
        X = pd.concat(parts, axis=1)
        mm = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63, min_child_samples=20,
                                subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
                                random_state=42, verbose=-1)
        mm.fit(X.iloc[a], y[a]); oof[b] = mm.predict_proba(X.iloc[b])[:, 1]
    print(f'{name:16s} undecidedAUC={roc_auc_score(y[und],oof[und]):.4f} '
          f'singletonAUC={roc_auc_score(y[BK==0],oof[BK==0]):.4f} allAUC={roc_auc_score(y,oof):.4f}')
    np.save(f'artifacts/oof_stack_{int(use)}.npy', oof)
