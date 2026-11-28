"""End-to-end fold-safe evaluation: provenance rules + pairwise title
discriminator for multi-title groups + row-wise model for the rest."""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
import lightgbm as lgb
from common import load, build_idf
from charfeat import char_feats
from struct2 import Struct
from pairwise import diff_feats, make_pairs, flip_diff
import feats2

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--nsyn', type=int, default=40000); A = ap.parse_args()

tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
TT = ALL.title.tolist(); CC = ALL.content.tolist()
st = Struct(TT, CC)
S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
               pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
C = char_feats(ALL.title, ALL.content)
R = pd.concat([pd.read_parquet('artifacts/R_train.parquet'),
               pd.read_parquet('artifacts/R_test.parquet')], ignore_index=True)
AB = pd.concat([pd.read_parquet('artifacts/A_train.parquet'),
                pd.read_parquet('artifacts/A_test.parquet')], ignore_index=True)
SL = pd.concat([pd.read_parquet('artifacts/SL_train.parquet'),
                pd.read_parquet('artifacts/SL_test.parquet')], ignore_index=True)
RT = pd.concat([pd.read_parquet('artifacts/RT_train.parquet'),
                pd.read_parquet('artifacts/RT_test.parquet')], ignore_index=True)
KS = pd.DataFrame({'k_syn': np.load('artifacts/stack.npy').astype(np.float32)})
lex = pickle.load(open('artifacts/lex.pkl','rb')); ent = lex['ent']
idf, DEF = build_idf(list(tr.content)+list(te.content))
MATCH = feats2.Matcher(lex['ent'], lex['vi'], lex['E'], idf, DEF)
aug = pd.read_parquet('artifacts/aug3.parquet'); Sa = pd.read_parquet('artifacts/X_aug3.parquet')
ABa = pd.read_parquet('artifacts/A_aug3.parquet')
labels_all = np.r_[y, np.full(len(te), -1)]

# ---- precompute synthetic pair features once ----
t0 = time.time(); rng = np.random.default_rng(0)
pick = rng.choice(len(aug), min(A.nsyn, len(aug)), replace=False)
src = aug.src.values[pick]
dfs = [diff_feats(tr.title[int(i)], aug.title.iloc[k], tr.content[int(i)], idf, DEF, ent, MATCH)
       for i, k in zip(src, pick)]
SP = pd.concat([S, AB], axis=1)
SPa = pd.concat([Sa, ABa], axis=1)[SP.columns]
Xs = make_pairs(SP.iloc[src.astype(int)], SPa.iloc[pick], dfs)
flip = [flip_diff(d) for d in dfs]
Xs2 = make_pairs(SPa.iloc[pick].reset_index(drop=True), SP.iloc[src.astype(int)].reset_index(drop=True), flip)[Xs.columns]
Xsyn = pd.concat([Xs, Xs2], ignore_index=True)
ysyn = np.r_[np.ones(len(Xs)), np.zeros(len(Xs2))]
gsyn = np.r_[st.gi[src.astype(int)], st.gi[src.astype(int)]]
print(f'synthetic pairs {len(Xsyn)} {time.time()-t0:.0f}s', flush=True)

# ---- all ordered distinct-title pairs among ALL rows (train+test) ----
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
print(f'distinct-title ordered pairs: {len(pairs)}', flush=True)
t0 = time.time()
dp = [diff_feats(TT[i], TT[j], CC[i], idf, DEF, ent, MATCH) for i, j, _ in pairs]
Xp = make_pairs(SP.iloc[pairs[:,0]], SP.iloc[pairs[:,1]], dp)[Xsyn.columns]
print(f'pair feats {time.time()-t0:.0f}s', flush=True)

grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S.iloc[:ntr], y, grp))
oof_row = np.zeros(ntr); pair_p = np.full(len(pairs), np.nan)
for fi, (a, b) in enumerate(splits):
    vis = np.zeros(st.n, bool); vis[a] = True
    G = st.build(vis, labels_all)
    X = pd.concat([S, C, R, AB, SL, RT, KS, G], axis=1)
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63, min_child_samples=20,
                           subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
                           random_state=42, verbose=-1)
    m.fit(X.iloc[a], y[a]); oof_row[b] = m.predict_proba(X.iloc[b])[:, 1]
    # pairwise model, trained only on train-fold groups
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
    yT = np.r_[np.array(lr), ysyn[sm]]
    sw = np.r_[np.ones(len(lr)) * 3.0, np.ones(sm.sum())]
    pm = lgb.LGBMClassifier(n_estimators=1200, learning_rate=.03, num_leaves=63, min_child_samples=30,
                            subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1.,
                            random_state=42, verbose=-1)
    pm.fit(XT, yT, sample_weight=sw)
    valg = set(grp[b].tolist())
    msk = np.array([g in valg for g in pairs[:, 2]])
    if msk.any(): pair_p[msk] = pm.predict_proba(Xp[msk])[:, 1]
    print(f'  fold{fi} done', flush=True)

# ---- per-row pairwise probability: mean win-rate of my title vs the others ----
row_pair = np.full(st.n, np.nan)
byrow = {}
for k, (i, j, g) in enumerate(pairs):
    if not np.isnan(pair_p[k]): byrow.setdefault(i, []).append(pair_p[k])
for g, mem in st.members.items():
    if st.ntit[mem[0]] < 2: continue
    tscore = {}
    for i in mem:
        if i in byrow: tscore[st.nt[i]] = float(np.mean(byrow[i]))
    for i in mem:
        if st.nt[i] in tscore: row_pair[i] = tscore[st.nt[i]]

def assemble(w_pair):
    p = oof_row.copy()
    for i in range(ntr):
        g = st.gi[i]
        if st.raw[i] == 1:
            p[i] = 1.0
        elif st.true_t[g]:
            p[i] = 1.0 if st.nt[i] in st.true_t[g] else 0.0
        elif st.ntit[i] >= 2 and not np.isnan(row_pair[i]):
            p[i] = w_pair * row_pair[i] + (1 - w_pair) * oof_row[i]
    return p

def sc(p, tag):
    ths = np.arange(.02, .99, .005)
    s = [f1_score(y, (p > t).astype(int), average='macro') for t in ths]
    j = int(np.argmax(s))
    print(f'{tag:34s} AUC={roc_auc_score(y,p):.4f}  macroF1={s[j]:.4f} @thr={ths[j]:.3f}')
    return s[j], ths[j]

sc(oof_row, 'row-wise only')
bk = st.build(np.r_[np.ones(ntr,bool),np.zeros(len(te),bool)], labels_all).s_bucket.values[:ntr]
for k,nm in {0:'singleton',1:'same-title twin',3:'multi clean w/RAW',4:'multi no-RAW'}.items():
    m = bk==k
    if m.sum() and len(set(y[m]))>1:
        print(f'    [{nm:18s}] n={m.sum():5d} negrate={1-y[m].mean():.3f} AUC={roc_auc_score(y[m],oof_row[m]):.4f}')
BK = st.build(np.r_[np.ones(ntr, bool), np.zeros(len(te), bool)], labels_all).s_bucket.values[:ntr]

def bucket_thresholds(p, idx):
    """per-bucket thresholds fitted by coordinate ascent on the GLOBAL macro-F1
    (optimising each bucket's own F1 in isolation is the wrong objective)."""
    ths = np.arange(.02, .99, .01)
    ks = [k for k in np.unique(BK) if (BK[idx] == k).sum() >= 30 and len(set(y[idx[BK[idx] == k]])) > 1]
    g = ths[int(np.argmax([f1_score(y[idx], (p[idx] > t).astype(int), average='macro') for t in ths]))]
    cur = {k: g for k in ks}
    def ev(c):
        pr = (p[idx] > g).astype(int)
        for k, t in c.items():
            m = BK[idx] == k
            pr[m] = (p[idx][m] > t).astype(int)
        return f1_score(y[idx], pr, average='macro')
    best = ev(cur)
    for _ in range(3):
        for k in ks:
            for t in ths:
                trial = dict(cur); trial[k] = t
                v = ev(trial)
                if v > best + 1e-6:
                    best, cur = v, trial
    return cur

def apply_bt(p, bt, gt):
    pred = (p > gt).astype(int)
    for k, t in bt.items():
        if t is None: continue
        m = BK == k
        pred[m] = (p[m] > t).astype(int)
    return pred

def nested_bucket(p):
    """per-bucket thresholds, fitted on the other folds only"""
    pred = np.zeros(ntr, int)
    ths = np.arange(.02, .99, .005)
    for a, b in splits:
        g = ths[int(np.argmax([f1_score(y[a], (p[a] > t).astype(int), average='macro') for t in ths]))]
        bt = bucket_thresholds(p, a)
        pr = apply_bt(p, bt, g)
        pred[b] = pr[b]
    return f1_score(y, pred, average='macro')

def nested(p):
    """threshold picked on the other folds only - never on what we score"""
    pred = np.zeros(ntr, int)
    for a, b in splits:
        ths = np.arange(.02, .99, .005)
        sc_ = [f1_score(y[a], (p[a] > t).astype(int), average='macro') for t in ths]
        pred[b] = (p[b] > ths[int(np.argmax(sc_))]).astype(int)
    return f1_score(y, pred, average='macro')

best = (0, 0, 0)
for w in [0.0, 0.5, 0.7, 0.85, 1.0]:
    f1, th = sc(assemble(w), f'rules+pairwise (w={w})')
    if f1 > best[0]: best = (f1, th, w)
print(f'\nBEST macroF1={best[0]:.4f} @thr={best[1]:.3f} w_pair={best[2]}')
for w in [0.7, 0.85]:
    pw = assemble(w)
    print(f'HONEST nested-threshold macroF1 (w={w}) = {nested(pw):.4f}   per-bucket = {nested_bucket(pw):.4f}')
np.save('artifacts/oof_row.npy', oof_row); np.save('artifacts/row_pair.npy', row_pair)
np.save('artifacts/pairs.npy', pairs); np.save('artifacts/pair_p.npy', pair_p)
