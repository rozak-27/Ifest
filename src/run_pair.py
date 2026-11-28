import sys, os, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score
import lightgbm as lgb
from common import load, build_idf
from struct2 import Struct
from pairwise import diff_feats, make_pairs, flip_diff
import feats2

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
               pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
lex = pickle.load(open('artifacts/lex.pkl','rb')); ent = lex['ent']
idf, DEF = build_idf(list(tr.content)+list(te.content))
MATCH = feats2.Matcher(lex['ent'], lex['vi'], lex['E'], idf, DEF)
aug = pd.read_parquet('artifacts/aug3.parquet'); Sa = pd.read_parquet('artifacts/X_aug3.parquet')

# ---------- synthetic pairs: (true title, corrupted title) on the same article ----------
t0=time.time()
src = aug.src.values
rowsA, rowsB, dfs, lab, gid = [], [], [], [], []
rng = np.random.default_rng(0)
pick = rng.choice(len(aug), min(40000, len(aug)), replace=False)
for k in pick:
    i = int(src[k])
    d = diff_feats(tr.title[i], aug.title.iloc[k], tr.content[i], idf, DEF, ent, MATCH)
    rowsA.append(i); rowsB.append(k); dfs.append(d); lab.append(1); gid.append(st.gi[i])
FA = S.iloc[rowsA]; FB = Sa.iloc[rowsB]
Xs = make_pairs(FA, FB, dfs); ys = np.array(lab); gs = np.array(gid)
# symmetrise
Xs2 = make_pairs(FB.reset_index(drop=True), FA.reset_index(drop=True),
                 [flip_diff(d) for d in dfs])
Xs2 = Xs2[Xs.columns]
Xsyn = pd.concat([Xs, Xs2], ignore_index=True); ysyn = np.r_[ys, 1-ys]; gsyn = np.r_[gs, gs]
print(f'synthetic pairs {len(Xsyn)}  {time.time()-t0:.0f}s', flush=True)

# ---------- real pairs from multi-title train groups ----------
rA, rB, dr, lr, gr = [], [], [], [], []
for g, mem in st.members.items():
    if st.ntit[mem[0]] < 2: continue
    m = [i for i in mem if i < ntr]
    if len(m) < 2: continue
    for x in range(len(m)):
        for z in range(len(m)):
            if x == z: continue
            i, j = m[x], m[z]
            if st.nt[i] == st.nt[j]: continue
            if y[i] == y[j]: continue
            rA.append(i); rB.append(j); lr.append(int(y[i] == 1)); gr.append(g)
            dr.append(diff_feats(tr.title[i], tr.title[j], tr.content[i], idf, DEF, ent, MATCH))
Xr = make_pairs(S.iloc[rA], S.iloc[rB], dr)[Xsyn.columns]
yr = np.array(lr); grp_r = np.array(gr)
print(f'real pairs {len(Xr)} (from {len(set(gr))} groups)', flush=True)

cv = GroupKFold(5); oof = np.zeros(len(Xr))
for a, b in cv.split(Xr, yr, grp_r):
    ga = set(grp_r[a])
    sm = np.isin(gsyn, list(ga)) | ~np.isin(gsyn, list(set(grp_r)))
    XT = pd.concat([Xr.iloc[a], Xsyn[sm]], ignore_index=True)
    yT = np.r_[yr[a], ysyn[sm]]
    sw = np.r_[np.ones(len(a)) * 3.0, np.ones(sm.sum())]
    m = lgb.LGBMClassifier(n_estimators=1200, learning_rate=.03, num_leaves=63,
                           min_child_samples=30, subsample=.8, subsample_freq=1,
                           colsample_bytree=.7, reg_lambda=1., random_state=42, verbose=-1)
    m.fit(XT, yT, sample_weight=sw)
    oof[b] = m.predict_proba(Xr.iloc[b])[:, 1]
print(f'\nPAIRWISE  AUC={roc_auc_score(yr,oof):.4f}  acc={accuracy_score(yr,(oof>.5).astype(int)):.4f}')
np.save('artifacts/pair_oof.npy', oof)
np.save('artifacts/pair_rows.npy', np.array([rA, rB]))
