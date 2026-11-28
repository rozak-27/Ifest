"""Does the row model do better when it stops training on rows the rules already decide?"""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
import lightgbm as lgb
from common import load, build_idf
from charfeat import char_feats
from struct2 import Struct

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
               pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
C = char_feats(ALL.title, ALL.content)
R = pd.concat([pd.read_parquet('artifacts/R_train.parquet'), pd.read_parquet('artifacts/R_test.parquet')], ignore_index=True)
AB = pd.concat([pd.read_parquet('artifacts/A_train.parquet'), pd.read_parquet('artifacts/A_test.parquet')], ignore_index=True)
labels_all = np.r_[y, np.full(len(te), -1)]
grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S.iloc[:ntr], y, grp))
BK = st.build(np.r_[np.ones(ntr,bool), np.zeros(len(te),bool)], labels_all).s_bucket.values[:ntr]
# rows the provenance rules already settle
decided = np.array([st.raw[i] == 1 or bool(st.true_t[st.gi[i]]) for i in range(ntr)])
print(f'rule-decided train rows: {decided.sum()} / {ntr}')

def run(name, only_undecided, cw):
    oof = np.zeros(ntr)
    for a, b in splits:
        vis = np.zeros(st.n, bool); vis[a] = True
        X = pd.concat([S, C, R, AB, st.build(vis, labels_all)], axis=1)
        at = a[~decided[a]] if only_undecided else a
        m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63, min_child_samples=20,
                               subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
                               class_weight=cw, random_state=42, verbose=-1)
        m.fit(X.iloc[at], y[at]); oof[b] = m.predict_proba(X.iloc[b])[:, 1]
    sm = BK == 0
    und = ~decided
    print(f'{name:34s} singletonAUC={roc_auc_score(y[sm],oof[sm]):.4f} '
          f'undecidedAUC={roc_auc_score(y[und],oof[und]):.4f} allAUC={roc_auc_score(y,oof):.4f}')
    np.save(f'artifacts/oofrow_{name.replace(" ","_").replace("+","")}.npy', oof)
    return oof

run('A all rows, no weight', False, None)
run('B undecided only', True, None)
run('C all rows, balanced', False, 'balanced')
run('D undecided + balanced', True, 'balanced')
