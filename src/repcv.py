"""Repeated grouped CV: single-split CV here carries ~+/-0.005 noise, which is
the same size as the effects being compared. Averaging over several fold seeds
is what makes an ablation trustworthy (v4 beat v3 on one split and lost on the
leaderboard - exactly the failure mode this avoids)."""
import sys, os, itertools, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
import lightgbm as lgb
from common import load
from charfeat import char_feats
from struct2 import Struct

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=3); A = ap.parse_args()
tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
def P(n): return pd.read_parquet(f'artifacts/{n}')
S = pd.concat([P('X_train_real.parquet'), P('X_test.parquet')], ignore_index=True)
AB = pd.concat([P('A_train.parquet'), P('A_test.parquet')], ignore_index=True)
R = pd.concat([P('R_train.parquet'), P('R_test.parquet')], ignore_index=True)
SL = pd.concat([P('SL_train.parquet'), P('SL_test.parquet')], ignore_index=True)
RT = pd.concat([P('RT_train.parquet'), P('RT_test.parquet')], ignore_index=True)
KS = pd.DataFrame({'k_syn': np.load('artifacts/stack.npy').astype(np.float32)})
FT = pd.concat([P('FT_train.parquet'), P('FT_test.parquet')], ignore_index=True)
SAL = pd.concat([P('SAL_train.parquet'), P('SAL_test.parquet')], ignore_index=True)
C = char_feats(ALL.title, ALL.content)
lab = np.r_[y, np.full(len(te), -1)]
grp = st.gi[:ntr]
BLOCKS = {'S': S, 'C': C, 'R': R, 'AB': AB, 'SL': SL, 'RT': RT, 'KS': KS, 'FT': FT, 'SAL': SAL}
CFGS = {
    'base (v3)':        ['S','C','R','AB','KS'],
    '+SL':              ['S','C','R','AB','KS','SL'],
    '+RT':              ['S','C','R','AB','KS','RT'],
    '+SL+RT (v4)':      ['S','C','R','AB','KS','SL','RT'],
    'no KS':            ['S','C','R','AB'],
    'no R (repair)':    ['S','C','AB','KS'],
    'semantic only':    ['S','AB'],
    '+FT':              ['S','C','R','AB','KS','FT'],
    '+FT+SL+RT':        ['S','C','R','AB','KS','FT','SL','RT'],
    '+SAL':             ['S','C','R','AB','KS','SAL'],
    '+FT+SAL':          ['S','C','R','AB','KS','FT','SAL'],
    'SEMUA':            ['S','C','R','AB','KS','FT','SL','RT','SAL'],
}
THS = np.arange(.02, .99, .005)
res = {}
for nm, keys in CFGS.items():
    scores, aucs, csaucs = [], [], []
    for sd in range(A.seeds):
        splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42+sd*13).split(S.iloc[:ntr], y, grp))
        oof = np.zeros(ntr)
        for a, b in splits:
            vis = np.zeros(st.n, bool); vis[a] = True
            X = pd.concat([BLOCKS[k] for k in keys] + [st.build(vis, lab)], axis=1)
            m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63,
                                   min_child_samples=20, subsample=.8, subsample_freq=1,
                                   colsample_bytree=.8, reg_lambda=1., random_state=42, verbose=-1)
            m.fit(X.iloc[a], y[a]); oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        # nested threshold, so the reported number is unbiased
        pred = np.zeros(ntr, int)
        for a, b in splits:
            t = THS[int(np.argmax([f1_score(y[a], (oof[a] > t).astype(int), average='macro') for t in THS]))]
            pred[b] = (oof[b] > t).astype(int)
        scores.append(f1_score(y, pred, average='macro'))
        aucs.append(roc_auc_score(y, oof))
        cs = (st.build(vis, lab).s_bucket.values[:ntr] == 0) & (st.raw[:ntr] == 0)
        csaucs.append(roc_auc_score(y[cs], oof[cs]))
    res[nm] = (np.mean(scores), np.std(scores), np.mean(aucs), np.mean(csaucs))
    print(f'{nm:18s} macroF1={np.mean(scores):.4f} +/-{np.std(scores):.4f}  '
          f'AUC={np.mean(aucs):.4f}  cleanSingletonAUC={np.mean(csaucs):.4f}', flush=True)
best = max(res.items(), key=lambda kv: kv[1][0])
print(f'\nTERBAIK: {best[0]}  ({best[1][0]:.4f})')
