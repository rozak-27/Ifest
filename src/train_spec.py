"""Specialist for the UNRESOLVED bucket + end-to-end scoring.

rule=1 -> positive (raw-text provenance), rule=0 -> negative (contradicts a
recovered true title), rule=-1 -> decided by this model. Reported macro-F1 is
always the combined, full-train number so it is directly comparable to the LB.
"""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
from common import load, low

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = argparse.ArgumentParser()
P.add_argument('--model', default='gbm', choices=['gbm', 'nn'])
P.add_argument('--epochs', type=int, default=14)
P.add_argument('--bs', type=int, default=128)
P.add_argument('--lr', type=float, default=1.2e-3)
P.add_argument('--tlen', type=int, default=24)
P.add_argument('--clen', type=int, default=256)
P.add_argument('--nsyn', type=int, default=14000)
P.add_argument('--hid', type=int, default=192)
P.add_argument('--drop', type=float, default=0.35)
P.add_argument('--seed', type=int, default=42)
P.add_argument('--folds', type=int, default=5)
P.add_argument('--only', type=int, default=-1)
P.add_argument('--dev', default='cuda')
P.add_argument('--tag', default='spec')
P.add_argument('--scope', default='all', choices=['all','unres'])
P.add_argument('--augw', type=float, default=0.35)
A = P.parse_args()

tr, te = load(); y = tr.label.values; ntr = len(tr)
S = pd.read_parquet('artifacts/X_train_real.parquet')
C = pd.read_parquet('artifacts/C_train.parquet')
G = pd.read_parquet('artifacts/G_train.parquet')
Sa = pd.read_parquet('artifacts/X_aug3.parquet')
Ca = pd.read_parquet('artifacts/C_aug3.parquet')
aug = pd.read_parquet('artifacts/aug3.parquet')
rule = G.g_rule.values
Ga = pd.DataFrame({c: np.full(len(aug), -1.0 if c == 'g_rule' or c == 'g_title_ok' or c == 'g_title_sim'
                              else 0.0, np.float32) for c in G.columns})
Ga['g_size'] = 1.0; Ga['g_n_true'] = 0.0
X = pd.concat([S, C, G], axis=1)
Xa = pd.concat([Sa, Ca, Ga], axis=1)[X.columns]

grp = pd.factorize(tr.content)[0]
ga = aug.src.map(lambda i: grp[i]).values
splits = list(StratifiedGroupKFold(A.folds, shuffle=True, random_state=42).split(X, y, grp))
UN = rule == -1

def combined_score(p_model):
    """p_model defined on unresolved rows; rules decide the rest."""
    p = np.where(rule == 1, 1.0, np.where(rule == 0, 0.0, p_model))
    ths = np.arange(.02, .99, .005)
    sc = [f1_score(y, (p > t).astype(int), average='macro') for t in ths]
    j = int(np.argmax(sc))
    return sc[j], ths[j], p

oof = np.full(ntr, 0.5)

if A.model == 'gbm':
    import lightgbm as lgb
    for fi, (a, b) in enumerate(splits):
        at = a[UN[a]] if A.scope=='unres' else a
        sel = np.where(np.isin(ga, list(set(grp[at].tolist()))))[0]
        if A.augw<=0: sel = sel[:0]
        XT = pd.concat([X.iloc[at], Xa.iloc[sel]], ignore_index=True)
        yT = np.r_[y[at], np.zeros(len(sel), int)]
        sw = np.r_[np.ones(len(at)), np.full(len(sel), max(A.augw,0.0))]
        m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=.03, num_leaves=63,
                               min_child_samples=20, subsample=.8, subsample_freq=1,
                               colsample_bytree=.8, reg_lambda=1., random_state=42, verbose=-1)
        m.fit(XT, yT, sample_weight=sw)
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        print(f'  fold{fi} done', flush=True)
else:
    import torch, torch.nn as nn
    from nn_model import ESIM
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    DEV = A.dev if torch.cuda.is_available() else 'cpu'
    lex = pickle.load(open('artifacts/lex.pkl', 'rb'))
    cnt = Counter()
    for s in list(tr.title) + list(te.title) + list(tr.content) + list(te.content):
        cnt.update(low(s))
    vocab = ['<pad>', '<unk>'] + [w for w, c in cnt.most_common() if c >= 3]
    wi = {w: i for i, w in enumerate(vocab)}
    E0 = np.random.RandomState(A.seed).normal(0, .1, (len(vocab), 200)).astype(np.float32); E0[0] = 0
    for w, i in wi.items():
        j = lex['vi'].get(w)
        if j is not None: E0[i] = lex['E'][j]
    def enc(s, L):
        t = [wi.get(w, 1) for w in low(s)][:L]
        return t + [0] * (L - len(t))
    CACHE = f'artifacts/encspec_{A.tlen}_{A.clen}.npz'
    if os.path.exists(CACHE):
        z = np.load(CACHE); Tr, Cr, Ta, Ca_ = z['Tr'], z['Cr'], z['Ta'], z['Ca']
    else:
        Tr = np.array([enc(s, A.tlen) for s in tr.title], np.int64)
        Cr = np.array([enc(s, A.clen) for s in tr.content], np.int64)
        Ta = np.array([enc(s, A.tlen) for s in aug.title], np.int64)
        Ca_ = np.array([enc(s, A.clen) for s in aug.content], np.int64)
        np.savez(CACHE, Tr=Tr, Cr=Cr, Ta=Ta, Ca=Ca_)
    mu, sd = X.mean(), X.std().replace(0, 1)
    FR = ((X - mu) / sd).clip(-8, 8).values.astype(np.float32)
    FA = ((Xa - mu) / sd).clip(-8, 8).values.astype(np.float32)
    NF = FR.shape[1]
    print(f'vocab={len(vocab)} dev={DEV} nfeat={NF}', flush=True)
    folds = range(A.folds) if A.only < 0 else [A.only]
    for fi in folds:
        a, b = splits[fi]
        at = a[UN[a]] if A.scope=='unres' else a
        pool = np.where(np.isin(ga, list(set(grp[at].tolist()))))[0]
        model = ESIM(len(vocab), 200, A.hid, E0, A.drop, NF).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-5)
        steps = A.epochs * ((len(at) + A.nsyn) // A.bs + 2)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=steps, pct_start=.15)
        lossf = nn.BCEWithLogitsLoss(); rng = np.random.default_rng(A.seed + fi)
        Tv = torch.tensor(Tr[b]).to(DEV); Cv = torch.tensor(Cr[b]).to(DEV); Fv = torch.tensor(FR[b]).to(DEV)
        bestf1, bestp = -1, None
        for ep in range(A.epochs):
            model.train()
            syn = rng.choice(pool, min(A.nsyn, len(pool)), replace=False)
            allidx = np.concatenate([at, ntr + syn]); rng.shuffle(allidx)
            tl = n = 0
            for i in range(0, len(allidx), A.bs):
                bi = allidx[i:i + A.bs]; r = bi < ntr; s = ~r
                T = np.empty((len(bi), A.tlen), np.int64); Cc = np.empty((len(bi), A.clen), np.int64)
                Ff = np.empty((len(bi), NF), np.float32); yy = np.empty(len(bi), np.float32)
                if r.any():
                    ri = bi[r]; T[r], Cc[r], Ff[r], yy[r] = Tr[ri], Cr[ri], FR[ri], y[ri]
                if s.any():
                    si = bi[s] - ntr; T[s], Cc[s], Ff[s], yy[s] = Ta[si], Ca_[si], FA[si], 0
                T = torch.tensor(T).to(DEV); Cc = torch.tensor(Cc).to(DEV)
                Ff = torch.tensor(Ff).to(DEV); yy = torch.tensor(yy).to(DEV)
                opt.zero_grad(); o = model(T, Cc, Ff); l = lossf(o, yy); l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sch.step()
                tl += l.item() * len(bi); n += len(bi)
            model.eval(); pv = []
            with torch.no_grad():
                for i in range(0, len(b), 512):
                    pv.append(torch.sigmoid(model(Tv[i:i+512], Cv[i:i+512], Fv[i:i+512])).float().cpu().numpy())
            pv = np.concatenate(pv)
            mk = UN[b]
            auc = roc_auc_score(y[b][mk], pv[mk]) if len(set(y[b][mk])) > 1 else float('nan')
            tmp = oof.copy(); tmp[b] = pv
            f1, th, _ = combined_score(tmp)
            print(f'  f{fi} ep{ep+1:02d} loss={tl/n:.4f} unresAUC={auc:.4f} combF1={f1:.4f}', flush=True)
            if f1 > bestf1:
                bestf1, bestp = f1, pv
                torch.save(model.state_dict(), f'artifacts/{A.tag}_f{fi}.pt')
        oof[b] = bestp
        np.save(f'artifacts/oof_{A.tag}_f{fi}.npy', oof)

f1, th, p = combined_score(oof)
mk = UN
print(f'\n[{A.model}] unresolved AUC={roc_auc_score(y[mk],oof[mk]):.4f}')
print(f'[{A.model}] COMBINED macroF1={f1:.4f} @thr={th:.3f}')
np.save(f'artifacts/oof_{A.tag}.npy', oof)
