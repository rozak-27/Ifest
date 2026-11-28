"""Seed-averaged assembly + soft/hard group decoding."""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
import lightgbm as lgb
from catboost import CatBoostClassifier
from common import load, build_idf
from charfeat import char_feats
from struct2 import Struct
from pairwise import diff_feats, make_pairs, flip_diff
import feats2

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--nsyn', type=int, default=50000)
ap.add_argument('--cat', action='store_true')
A = ap.parse_args()

tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
TT, CC = ALL.title.tolist(), ALL.content.tolist()
st = Struct(TT, CC)
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
               pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
C = char_feats(ALL.title, ALL.content)
R = pd.concat([pd.read_parquet('artifacts/R_train.parquet'),
               pd.read_parquet('artifacts/R_test.parquet')], ignore_index=True)
AB = pd.concat([pd.read_parquet('artifacts/A_train.parquet'),
                pd.read_parquet('artifacts/A_test.parquet')], ignore_index=True)
lex = pickle.load(open('artifacts/lex.pkl','rb')); ent = lex['ent']
idf, DEF = build_idf(list(tr.content)+list(te.content))
MATCH = feats2.Matcher(lex['ent'], lex['vi'], lex['E'], idf, DEF)
aug = pd.read_parquet('artifacts/aug3.parquet'); Sa = pd.read_parquet('artifacts/X_aug3.parquet')
ABa = pd.read_parquet('artifacts/A_aug3.parquet')
SP = pd.concat([S, AB], axis=1)
SPa = pd.concat([Sa, ABa], axis=1)[SP.columns]
labels_all = np.r_[y, np.full(len(te), -1)]

rng = np.random.default_rng(0)
pick = rng.choice(len(aug), min(A.nsyn, len(aug)), replace=False)
src = aug.src.values[pick].astype(int)
dfs = [diff_feats(tr.title[i], aug.title.iloc[k], tr.content[i], idf, DEF, ent, MATCH) for i, k in zip(src, pick)]
Xs = make_pairs(SP.iloc[src], SPa.iloc[pick], dfs)
flip = [flip_diff(d) for d in dfs]
Xs2 = make_pairs(SPa.iloc[pick].reset_index(drop=True), SP.iloc[src].reset_index(drop=True), flip)[Xs.columns]
Xsyn = pd.concat([Xs, Xs2], ignore_index=True)
ysyn = np.r_[np.ones(len(Xs)), np.zeros(len(Xs2))]; gsyn = np.r_[st.gi[src], st.gi[src]]

pairs = []
for g, mem in st.members.items():
    if st.ntit[mem[0]] < 2: continue
    seen = {}
    for i in mem: seen.setdefault(st.nt[i], i)
    reps = list(seen.values())
    for x in reps:
        for z in reps:
            if x != z: pairs.append((x, z, g))
pairs = np.array(pairs)
dp = [diff_feats(TT[i], TT[j], CC[i], idf, DEF, ent, MATCH) for i, j, _ in pairs]
Xp = make_pairs(SP.iloc[pairs[:,0]], SP.iloc[pairs[:,1]], dp)[Xsyn.columns]
print(f'pairs {len(pairs)}  synthetic {len(Xsyn)}', flush=True)

grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S.iloc[:ntr], y, grp))
oof_row = np.zeros(ntr); pair_p = np.full(len(pairs), np.nan)
t0 = time.time()
for fi, (a, b) in enumerate(splits):
    vis = np.zeros(st.n, bool); vis[a] = True
    G = st.build(vis, labels_all)
    X = pd.concat([S, C, R, AB, G], axis=1)
    acc = np.zeros(len(b)); nm = 0
    for sd in range(A.seeds):
        m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63, min_child_samples=20,
                               subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
                               random_state=42+sd*101, verbose=-1)
        m.fit(X.iloc[a], y[a]); acc += m.predict_proba(X.iloc[b])[:, 1]; nm += 1
    if A.cat:
        cb = CatBoostClassifier(iterations=1200, learning_rate=.04, depth=7, l2_leaf_reg=3,
                                random_seed=42, verbose=0, allow_writing_files=False)
        cb.fit(X.iloc[a], y[a]); acc += cb.predict_proba(X.iloc[b])[:, 1]; nm += 1
    oof_row[b] = acc / nm
    ga = set(grp[a].tolist())
    rA, rB, dr, lr = [], [], [], []
    for g, mem in st.members.items():
        if g not in ga or st.ntit[mem[0]] < 2: continue
        mm = [i for i in mem if i < ntr and vis[i]]
        for x in mm:
            for z in mm:
                if x == z or st.nt[x] == st.nt[z] or y[x] == y[z]: continue
                rA.append(x); rB.append(z); lr.append(int(y[x] == 1))
                dr.append(diff_feats(TT[x], TT[z], CC[x], idf, DEF, ent, MATCH))
    sm = np.isin(gsyn, list(ga))
    XT = pd.concat([make_pairs(SP.iloc[rA], SP.iloc[rB], dr)[Xsyn.columns], Xsyn[sm]], ignore_index=True)
    yT = np.r_[np.array(lr), ysyn[sm]]; sw = np.r_[np.ones(len(lr))*3.0, np.ones(sm.sum())]
    valg = set(grp[b].tolist()); msk = np.array([g in valg for g in pairs[:, 2]])
    pa = np.zeros(msk.sum()); nn2 = 0
    for sd in range(A.seeds):
        pm = lgb.LGBMClassifier(n_estimators=1200, learning_rate=.03, num_leaves=63, min_child_samples=30,
                                subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1.,
                                random_state=7+sd*77, verbose=-1)
        pm.fit(XT, yT, sample_weight=sw); pa += pm.predict_proba(Xp[msk])[:, 1]; nn2 += 1
    pair_p[msk] = pa / nn2
    print(f'  fold{fi} {time.time()-t0:.0f}s', flush=True)

row_pair = np.full(st.n, np.nan); byrow = {}
for k, (i, j, g) in enumerate(pairs):
    if not np.isnan(pair_p[k]): byrow.setdefault(i, []).append(pair_p[k])
for g, mem in st.members.items():
    if st.ntit[mem[0]] < 2: continue
    ts = {st.nt[i]: float(np.mean(byrow[i])) for i in mem if i in byrow}
    for i in mem:
        if st.nt[i] in ts: row_pair[i] = ts[st.nt[i]]

def assemble(w, hard=False):
    p = oof_row.copy()
    for i in range(ntr):
        g = st.gi[i]
        if st.raw[i] == 1: p[i] = 1.0
        elif st.true_t[g]: p[i] = 1.0 if st.nt[i] in st.true_t[g] else 0.0
        elif st.ntit[i] >= 2 and not np.isnan(row_pair[i]):
            p[i] = w * row_pair[i] + (1 - w) * oof_row[i]
    if hard:
        for g, mem in st.members.items():
            if st.ntit[mem[0]] < 2 or st.true_t[g]: continue
            cand = [i for i in mem if i < ntr and not np.isnan(row_pair[i])]
            if len(cand) < 2: continue
            lo = min(cand, key=lambda i: row_pair[i])
            for i in cand: p[i] = 0.02 if i == lo else 0.98
    return p

def sc(p, tag):
    ths = np.arange(.02, .99, .005)
    s = [f1_score(y, (p > t).astype(int), average='macro') for t in ths]
    j = int(np.argmax(s))
    print(f'{tag:32s} AUC={roc_auc_score(y,p):.4f}  macroF1={s[j]:.4f} @thr={ths[j]:.3f}')
    return s[j], ths[j]

best = (0, 0, None)
for w in [0.7, 0.85, 0.95, 1.0]:
    f1, th = sc(assemble(w), f'soft w={w}')
    if f1 > best[0]: best = (f1, th, ('soft', w))
f1, th = sc(assemble(1.0, hard=True), 'hard group decode')
if f1 > best[0]: best = (f1, th, ('hard', 1.0))
print(f'\nBEST macroF1={best[0]:.4f} @thr={best[1]:.3f} mode={best[2]}')
np.save('artifacts/oof_row2.npy', oof_row); np.save('artifacts/row_pair2.npy', row_pair)
pickle.dump({'best': best}, open('artifacts/best_cfg.pkl','wb'))
