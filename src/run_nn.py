"""5-fold ESIM over the semantic task; saves OOF for ensembling with the GBM.
Reports singleton-bucket AUC, which is the metric that actually binds."""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import load, low
from struct2 import Struct
from nn_model import ESIM

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=10)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--lr', type=float, default=1.2e-3)
ap.add_argument('--clen', type=int, default=256)
ap.add_argument('--tlen', type=int, default=24)
ap.add_argument('--hid', type=int, default=192)
ap.add_argument('--drop', type=float, default=0.35)
ap.add_argument('--nsyn', type=int, default=0)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--dev', default='cuda:0')
ap.add_argument('--tag', default='nnA')
A = ap.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed)
DEV = A.dev

tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
S = pd.read_parquet('artifacts/X_train_real.parquet')
R = pd.read_parquet('artifacts/R_train.parquet')
F = pd.concat([S, R], axis=1)
aug = pd.read_parquet('artifacts/aug3.parquet')
Fa = pd.concat([pd.read_parquet('artifacts/X_aug3.parquet'),
                pd.DataFrame(np.zeros((len(aug), R.shape[1]), np.float32), columns=R.columns)], axis=1)
mu, sd = F.mean(), F.std().replace(0, 1)
FR = ((F - mu) / sd).clip(-8, 8).values.astype(np.float32)
FA = ((Fa[F.columns] - mu) / sd).clip(-8, 8).values.astype(np.float32)
NF = FR.shape[1]

lex = pickle.load(open('artifacts/lex.pkl','rb'))
cnt = Counter()
for s in list(tr.title)+list(te.title)+list(tr.content)+list(te.content): cnt.update(low(s))
vocab = ['<pad>','<unk>'] + [w for w, c in cnt.most_common() if c >= 3]
wi = {w: i for i, w in enumerate(vocab)}
E0 = np.random.RandomState(A.seed).normal(0, .1, (len(vocab), 200)).astype(np.float32); E0[0] = 0
for w, i in wi.items():
    j = lex['vi'].get(w)
    if j is not None: E0[i] = lex['E'][j]
def enc(s, L):
    t = [wi.get(w, 1) for w in low(s)][:L]
    return t + [0]*(L-len(t))
CA = f'artifacts/encnn_{A.tlen}_{A.clen}.npz'
if os.path.exists(CA):
    z = np.load(CA); Tr, Cr, Ta, Ca = z['Tr'], z['Cr'], z['Ta'], z['Ca']
else:
    Tr = np.array([enc(s, A.tlen) for s in tr.title], np.int64)
    Cr = np.array([enc(s, A.clen) for s in tr.content], np.int64)
    Ta = np.array([enc(s, A.tlen) for s in aug.title], np.int64)
    Ca = np.array([enc(s, A.clen) for s in aug.content], np.int64)
    np.savez(CA, Tr=Tr, Cr=Cr, Ta=Ta, Ca=Ca)
print(f'vocab={len(vocab)} nfeat={NF} dev={DEV}', flush=True)

grp = st.gi[:ntr]; ga = aug.src.map(lambda i: grp[i]).values
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(S, y, grp))
G = st.build(np.r_[np.ones(ntr,bool), np.zeros(len(te),bool)], np.r_[y, np.full(len(te),-1)])
bk = G.s_bucket.values[:ntr]
oof = np.zeros(ntr)
for fi, (a, b) in enumerate(splits):
    pool = np.where(np.isin(ga, list(set(grp[a].tolist()))))[0] if A.nsyn > 0 else np.array([], int)
    model = ESIM(len(vocab), 200, A.hid, E0, A.drop, NF).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-5)
    steps = A.epochs*((len(a)+A.nsyn)//A.bs+2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=steps, pct_start=.15)
    lossf = nn.BCEWithLogitsLoss(); rng = np.random.default_rng(A.seed+fi)
    Tv = torch.tensor(Tr[b]).to(DEV); Cv = torch.tensor(Cr[b]).to(DEV); Fv = torch.tensor(FR[b]).to(DEV)
    bestauc, bestp = -1, None
    for ep in range(A.epochs):
        model.train()
        syn = rng.choice(pool, min(A.nsyn, len(pool)), replace=False) if len(pool) else np.array([], int)
        idx = np.concatenate([a, ntr+syn]).astype(int); rng.shuffle(idx)
        tl = n = 0
        for i in range(0, len(idx), A.bs):
            bi = idx[i:i+A.bs]; r = bi < ntr; s = ~r
            T = np.empty((len(bi), A.tlen), np.int64); Cc = np.empty((len(bi), A.clen), np.int64)
            Ff = np.empty((len(bi), NF), np.float32); yy = np.empty(len(bi), np.float32)
            if r.any():
                ri = bi[r]; T[r], Cc[r], Ff[r], yy[r] = Tr[ri], Cr[ri], FR[ri], y[ri]
            if s.any():
                si = bi[s]-ntr; T[s], Cc[s], Ff[s], yy[s] = Ta[si], Ca[si], FA[si], 0
            T = torch.tensor(T).to(DEV); Cc = torch.tensor(Cc).to(DEV)
            Ff = torch.tensor(Ff).to(DEV); yy = torch.tensor(yy).to(DEV)
            opt.zero_grad(); o = model(T, Cc, Ff); l = lossf(o, yy); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sch.step()
            tl += l.item()*len(bi); n += len(bi)
        model.eval(); pv = []
        with torch.no_grad():
            for i in range(0, len(b), 512):
                pv.append(torch.sigmoid(model(Tv[i:i+512], Cv[i:i+512], Fv[i:i+512])).float().cpu().numpy())
        pv = np.concatenate(pv)
        sm = bk[b] == 0
        sa = roc_auc_score(y[b][sm], pv[sm]) if len(set(y[b][sm])) > 1 else float('nan')
        oa = roc_auc_score(y[b], pv)
        print(f'  f{fi} ep{ep+1:02d} loss={tl/n:.4f} AUC={oa:.4f} singletonAUC={sa:.4f}', flush=True)
        if sa > bestauc: bestauc, bestp = sa, pv
    oof[b] = bestp
    print(f' FOLD{fi} singletonAUC={bestauc:.4f}', flush=True)
sm = bk == 0
print(f'\n[{A.tag}] overall AUC={roc_auc_score(y,oof):.4f}  singleton AUC={roc_auc_score(y[sm],oof[sm]):.4f}')
np.save(f'artifacts/oof_{A.tag}.npy', oof)
