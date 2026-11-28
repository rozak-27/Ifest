import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score
from common import load, low
from nn_model import ESIM

P = argparse.ArgumentParser()
P.add_argument('--fold', type=int, default=0)
P.add_argument('--folds', type=int, default=5)
P.add_argument('--epochs', type=int, default=12)
P.add_argument('--bs', type=int, default=64)
P.add_argument('--lr', type=float, default=1e-3)
P.add_argument('--tlen', type=int, default=24)
P.add_argument('--clen', type=int, default=256)
P.add_argument('--nsyn', type=int, default=10000)
P.add_argument('--hid', type=int, default=160)
P.add_argument('--drop', type=float, default=0.3)
P.add_argument('--seed', type=int, default=42)
P.add_argument('--allfolds', action='store_true')
P.add_argument('--tag', type=str, default='nn')
A = P.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed)
DEV = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')

tr, te = load()
lex = pickle.load(open('artifacts/lex.pkl', 'rb'))
aug = pd.read_parquet('artifacts/aug2.parquet')
Xr = pd.read_parquet('artifacts/X_train_real.parquet')
Xa = pd.read_parquet('artifacts/X_aug2.parquet')

mu, sd = Xr.mean(), Xr.std().replace(0, 1)
FR = ((Xr - mu) / sd).clip(-8, 8).values.astype(np.float32)
FA = ((Xa - mu) / sd).clip(-8, 8).values.astype(np.float32)
NF = FR.shape[1]

cnt = Counter()
for s in list(tr.title) + list(te.title) + list(tr.content) + list(te.content):
    cnt.update(low(s))
vocab = ['<pad>', '<unk>'] + [w for w, c in cnt.most_common() if c >= 3]
wi = {w: i for i, w in enumerate(vocab)}
E0 = np.random.RandomState(A.seed).normal(0, .1, (len(vocab), 200)).astype(np.float32); E0[0] = 0
hit = 0
for w, i in wi.items():
    j = lex['vi'].get(w)
    if j is not None:
        E0[i] = lex['E'][j]; hit += 1
print(f'vocab={len(vocab)} svd-init={hit} device={DEV} nfeat={NF}', flush=True)

def enc(s, L):
    t = [wi.get(w, 1) for w in low(s)][:L]
    return t + [0] * (L - len(t))

CACHE = f'artifacts/enc_{A.tlen}_{A.clen}.npz'
if os.path.exists(CACHE):
    z = np.load(CACHE); Tr, Cr, Ta, Ca = z['Tr'], z['Cr'], z['Ta'], z['Ca']
else:
    t0 = time.time()
    Tr = np.array([enc(s, A.tlen) for s in tr.title], np.int64)
    Cr = np.array([enc(s, A.clen) for s in tr.content], np.int64)
    Ta = np.array([enc(s, A.tlen) for s in aug.title], np.int64)
    Ca = np.array([enc(s, A.clen) for s in aug.content], np.int64)
    np.savez(CACHE, Tr=Tr, Cr=Cr, Ta=Ta, Ca=Ca); print(f'encoded {time.time()-t0:.0f}s', flush=True)

y = tr.label.values
cmap = {c: i for i, c in enumerate(pd.unique(tr.content))}
grp = tr.content.map(cmap).values
ga = aug.src.map(lambda i: grp[i]).values
splits = list(StratifiedGroupKFold(A.folds, shuffle=True, random_state=42).split(Xr, y, grp))

def run_fold(fi):
    a, b = splits[fi]
    syn_pool = np.where(np.isin(ga, list(set(grp[a].tolist()))))[0]
    model = ESIM(len(vocab), 200, A.hid, E0, A.drop, NF).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-5)
    nsteps = A.epochs * ((len(a) + A.nsyn) // A.bs + 2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=nsteps, pct_start=.15)
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(A.seed + fi)
    Tv = torch.tensor(Tr[b]).to(DEV); Cv = torch.tensor(Cr[b]).to(DEV); Fv = torch.tensor(FR[b]).to(DEV)
    best = (-1, None, .5)
    for ep in range(A.epochs):
        model.train()
        syn = rng.choice(syn_pool, min(A.nsyn, len(syn_pool)), replace=False)
        allidx = np.concatenate([a, len(tr) + syn]); rng.shuffle(allidx)
        tl = n = 0
        for i in range(0, len(allidx), A.bs):
            bi = allidx[i:i + A.bs]; r = bi < len(tr); s = ~r
            T = np.empty((len(bi), A.tlen), np.int64); C = np.empty((len(bi), A.clen), np.int64)
            Ff = np.empty((len(bi), NF), np.float32); yy = np.empty(len(bi), np.float32)
            if r.any():
                ri = bi[r]; T[r], C[r], Ff[r], yy[r] = Tr[ri], Cr[ri], FR[ri], y[ri]
            if s.any():
                si = bi[s] - len(tr); T[s], C[s], Ff[s], yy[s] = Ta[si], Ca[si], FA[si], 0
            T = torch.tensor(T).to(DEV); C = torch.tensor(C).to(DEV)
            Ff = torch.tensor(Ff).to(DEV); yy = torch.tensor(yy).to(DEV)
            opt.zero_grad(); o = model(T, C, Ff); l = lossf(o, yy)
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sch.step(); tl += l.item() * len(bi); n += len(bi)
        model.eval(); pv = []
        with torch.no_grad():
            for i in range(0, len(b), 256):
                pv.append(torch.sigmoid(model(Tv[i:i+256], Cv[i:i+256], Fv[i:i+256])).float().cpu().numpy())
        pv = np.concatenate(pv); auc = roc_auc_score(y[b], pv)
        ths = np.arange(.02, .99, .01)
        sc = [f1_score(y[b], (pv > t).astype(int), average='macro') for t in ths]
        j = int(np.argmax(sc))
        print(f'  f{fi} ep{ep+1:02d} loss={tl/n:.4f} AUC={auc:.4f} F1={sc[j]:.4f}@{ths[j]:.2f}', flush=True)
        if sc[j] > best[0]:
            best = (sc[j], pv, ths[j]); torch.save(model.state_dict(), f'artifacts/{A.tag}_f{fi}.pt')
    return best

oof = np.full(len(y), np.nan)
for fi in (range(A.folds) if A.allfolds else [A.fold]):
    sc, pv, th = run_fold(fi); oof[splits[fi][1]] = pv
    print(f'FOLD {fi} best macroF1={sc:.4f} @thr={th:.2f}', flush=True)
m = ~np.isnan(oof)
ths = np.arange(.02, .99, .01)
sc = [f1_score(y[m], (oof[m] > t).astype(int), average='macro') for t in ths]
j = int(np.argmax(sc))
print(f'\nOVERALL n={m.sum()} AUC={roc_auc_score(y[m],oof[m]):.4f} macroF1={sc[j]:.4f} @thr={ths[j]:.2f}')
np.save(f'artifacts/oof_{A.tag}.npy', oof)
