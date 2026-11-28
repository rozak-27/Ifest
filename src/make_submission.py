"""Final pipeline: CV (for thresholds + honest estimate) then full-data refit and predict.
Mirrors run_final.py exactly so the CV estimate describes what is submitted."""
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
ap = argparse.ArgumentParser()
ap.add_argument('--nsyn', type=int, default=40000)
ap.add_argument('--w', type=float, default=0.85)
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--out', default='subs/submission.csv')
A = ap.parse_args()

tr, te = load(); ntr = len(tr); nte = len(te); y = tr.label.values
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
FT = pd.concat([pd.read_parquet('artifacts/FT_train.parquet'),
                pd.read_parquet('artifacts/FT_test.parquet')], ignore_index=True)
SL = pd.concat([pd.read_parquet('artifacts/SL_train.parquet'),
                pd.read_parquet('artifacts/SL_test.parquet')], ignore_index=True)
RT = pd.concat([pd.read_parquet('artifacts/RT_train.parquet'),
                pd.read_parquet('artifacts/RT_test.parquet')], ignore_index=True)
lex = pickle.load(open('artifacts/lex.pkl','rb')); ent = lex['ent']
idf, DEF = build_idf(list(tr.content)+list(te.content))
MATCH = feats2.Matcher(ent, lex['vi'], lex['E'], idf, DEF)
aug = pd.read_parquet('artifacts/aug3.parquet')
Sa = pd.read_parquet('artifacts/X_aug3.parquet'); ABa = pd.read_parquet('artifacts/A_aug3.parquet')
labels_all = np.r_[y, np.full(nte, -1)]
SP = pd.concat([S, AB], axis=1); SPa = pd.concat([Sa, ABa], axis=1)[SP.columns]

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
print(f'pairs={len(pairs)} synthetic={len(Xsyn)}', flush=True)

def rowmodel(Xtr, ytr, Xpr):
    acc = np.zeros(len(Xpr))
    for sd in range(A.seeds):
        m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63, min_child_samples=20,
                               subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1.,
                               random_state=42+sd*101, verbose=-1)
        m.fit(Xtr, ytr); acc += m.predict_proba(Xpr)[:, 1]
    return acc / A.seeds

def pairmodel(XT, yT, sw, Xpr):
    acc = np.zeros(len(Xpr))
    for sd in range(A.seeds):
        m = lgb.LGBMClassifier(n_estimators=1200, learning_rate=.03, num_leaves=63, min_child_samples=30,
                               subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1.,
                               random_state=7+sd*77, verbose=-1)
        m.fit(XT, yT, sample_weight=sw); acc += m.predict_proba(Xpr)[:, 1]
    return acc / A.seeds

def real_pairs(groups, vis):
    rA, rB, dr, lr = [], [], [], []
    for g, mem in st.members.items():
        if g not in groups or st.ntit[mem[0]] < 2: continue
        mm = [i for i in mem if i < ntr and vis[i]]
        for x in mm:
            for z in mm:
                if x == z or st.nt[x] == st.nt[z] or y[x] == y[z]: continue
                rA.append(x); rB.append(z); lr.append(int(y[x] == 1))
                dr.append(diff_feats(TT[x], TT[z], CC[x], idf, DEF, ent, MATCH))
    return rA, rB, dr, np.array(lr)

grp = st.gi[:ntr]
ga_aug = aug.src.map(lambda i: grp[i]).values
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S.iloc[:ntr], y, grp))

# ---- stacked synthetic score (fold-safe); mixing synthetic rows into training
# distorts the model, but its score as a single feature is safely calibrated ----
def stackmodel(Xt, yt, Xp_):
    m = lgb.LGBMClassifier(n_estimators=800, learning_rate=.04, num_leaves=63, min_child_samples=30,
                           subsample=.8, subsample_freq=1, colsample_bytree=.7,
                           random_state=42, verbose=-1)
    m.fit(Xt, yt); return m.predict_proba(Xp_)[:, 1]

stack = np.zeros(st.n)
for a, b in splits:
    sel = np.where(np.isin(ga_aug, list(set(grp[a].tolist()))))[0]
    pos = a[y[a] == 1]
    stack[b] = stackmodel(pd.concat([SP.iloc[pos], SPa.iloc[sel]], ignore_index=True),
                          np.r_[np.ones(len(pos)), np.zeros(len(sel))], SP.iloc[b])
pos = np.where(y == 1)[0]
stack[ntr:] = stackmodel(pd.concat([SP.iloc[pos], SPa], ignore_index=True),
                         np.r_[np.ones(len(pos)), np.zeros(len(aug))], SP.iloc[ntr:])
ST = pd.DataFrame({'k_syn': stack.astype(np.float32)})
print(f'stack feature built', flush=True)

oof_row = np.zeros(ntr); pair_oof = np.full(len(pairs), np.nan)
t0 = time.time()
for fi, (a, b) in enumerate(splits):
    vis = np.zeros(st.n, bool); vis[a] = True
    X = pd.concat([S, C, R, AB, FT, SL, RT, ST, st.build(vis, labels_all)], axis=1)
    oof_row[b] = rowmodel(X.iloc[a], y[a], X.iloc[b])
    ga = set(grp[a].tolist())
    rA, rB, dr, lr = real_pairs(ga, vis)
    sm = np.isin(gsyn, list(ga))
    XT = pd.concat([make_pairs(SP.iloc[rA], SP.iloc[rB], dr)[Xsyn.columns], Xsyn[sm]], ignore_index=True)
    yT = np.r_[lr, ysyn[sm]]; sw = np.r_[np.ones(len(lr))*3.0, np.ones(sm.sum())]
    valg = set(grp[b].tolist()); msk = np.array([g in valg for g in pairs[:, 2]])
    if msk.any(): pair_oof[msk] = pairmodel(XT, yT, sw, Xp[msk])
    print(f'  cv fold{fi} {time.time()-t0:.0f}s', flush=True)

def to_rowpair(pp):
    rp = np.full(st.n, np.nan); byrow = {}
    for k, (i, j, g) in enumerate(pairs):
        if not np.isnan(pp[k]): byrow.setdefault(i, []).append(pp[k])
    for g, mem in st.members.items():
        if st.ntit[mem[0]] < 2: continue
        ts = {st.nt[i]: float(np.mean(byrow[i])) for i in mem if i in byrow}
        for i in mem:
            if st.nt[i] in ts: rp[i] = ts[st.nt[i]]
    return rp

def assemble(base, rp, w):
    p = base.copy()
    for i in range(len(p)):
        g = st.gi[i]
        if st.raw[i] == 1: p[i] = 1.0
        elif st.true_t[g]: p[i] = 1.0 if st.nt[i] in st.true_t[g] else 0.0
        elif st.ntit[i] >= 2 and not np.isnan(rp[i]): p[i] = w*rp[i] + (1-w)*base[i]
    return p

BK = st.build(np.r_[np.ones(ntr,bool), np.zeros(nte,bool)], labels_all).s_bucket.values
p_oof = assemble(oof_row, to_rowpair(pair_oof), A.w)

ths = np.arange(.02, .99, .005)

def smooth_thr(p, idx, half=4):
    """pick the centre of the best PLATEAU, not a single spiky argmax, so the
    threshold transfers to test instead of sitting on CV noise"""
    f = np.array([f1_score(y[idx], (p[idx] > t).astype(int), average='macro') for t in ths])
    sm = np.array([f[max(0,i-half):i+half+1].mean() for i in range(len(f))])
    return float(ths[int(np.argmax(sm))])

def fit_bt(p, idx):
    ks = [k for k in np.unique(BK[:ntr]) if (BK[idx]==k).sum() >= 30 and len(set(y[idx[BK[idx]==k]])) > 1]
    g = ths[int(np.argmax([f1_score(y[idx], (p[idx]>t).astype(int), average='macro') for t in ths]))]
    cur = {k: g for k in ks}
    def ev(c):
        pr = (p[idx] > g).astype(int)
        for k, t in c.items():
            m = BK[idx]==k; pr[m] = (p[idx][m] > t).astype(int)
        return f1_score(y[idx], pr, average='macro')
    best = ev(cur)
    for _ in range(3):
        for k in ks:
            for t in ths:
                tr_ = dict(cur); tr_[k] = t
                v = ev(tr_)
                if v > best + 1e-6: best, cur = v, tr_
    return g, cur

# honest estimates: threshold fitted on the other folds only
pred_s = np.zeros(ntr, int); pred_a = np.zeros(ntr, int)
for a, b in splits:
    pred_s[b] = (p_oof[b] > smooth_thr(p_oof, a)).astype(int)
    t = ths[int(np.argmax([f1_score(y[a], (p_oof[a] > t).astype(int), average='macro') for t in ths]))]
    pred_a[b] = (p_oof[b] > t).astype(int)
print(f'\nHONEST nested macroF1  argmax-thr = {f1_score(y,pred_a,average="macro"):.4f}'
      f'   smoothed-thr = {f1_score(y,pred_s,average="macro"):.4f}'
      f'   (AUC={roc_auc_score(y,p_oof[:ntr]):.4f})', flush=True)
honest = f1_score(y, pred_s, average='macro')
gfin = smooth_thr(p_oof, np.arange(ntr)); btfin = {}
print('final global threshold', round(gfin, 3))

# ---- refit on all train, predict test ----
vis = np.zeros(st.n, bool); vis[:ntr] = True
X = pd.concat([S, C, R, AB, FT, SL, RT, ST, st.build(vis, labels_all)], axis=1)
p_test_row = rowmodel(X.iloc[:ntr], y, X.iloc[ntr:])
rA, rB, dr, lr = real_pairs(set(grp.tolist()), vis)
XT = pd.concat([make_pairs(SP.iloc[rA], SP.iloc[rB], dr)[Xsyn.columns], Xsyn], ignore_index=True)
yT = np.r_[lr, ysyn]; sw = np.r_[np.ones(len(lr))*3.0, np.ones(len(ysyn))]
pp_full = pairmodel(XT, yT, sw, Xp)
base = np.r_[oof_row, p_test_row]
p_all = assemble(base, to_rowpair(pp_full), A.w)
pt = p_all[ntr:]
pred_t = (pt > gfin).astype(int)
for k, t in btfin.items():
    m = BK[ntr:] == k; pred_t[m] = (pt[m] > t).astype(int)
sub = pd.DataFrame({'id': te.id, 'label': pred_t})
os.makedirs('subs', exist_ok=True); sub.to_csv(A.out, index=False)
print(f'\nwrote {A.out}  negatives={ (pred_t==0).sum() } / {nte} = {(pred_t==0).mean():.4f}  (train {1-y.mean():.4f})')
print('per-bucket predicted negative rate vs train actual:')
for k in np.unique(BK[ntr:]):
    m = BK[ntr:]==k; mt = BK[:ntr]==k
    print(f'  bucket{int(k)} test n={m.sum():5d} predneg={1-pred_t[m].mean():.3f} | train negrate={1-y[mt].mean():.3f}')
np.save('artifacts/p_test.npy', pt); np.save('artifacts/p_oof_final.npy', p_oof[:ntr])
