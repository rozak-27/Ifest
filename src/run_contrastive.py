"""Train the contrastive cross-encoder and emit OOF grounding scores."""
import sys, os, time, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from collections import Counter
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import load, low
from struct2 import Struct
from corrupt2 import Corruptor2
from contrastive import CrossEncoder

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=18)
ap.add_argument('--bs', type=int, default=16)      # articles per batch
ap.add_argument('--K', type=int, default=12)        # candidates per article (1 pos + K-1 neg)
ap.add_argument('--lr', type=float, default=1.2e-3)
ap.add_argument('--tlen', type=int, default=24)
ap.add_argument('--clen', type=int, default=256)
ap.add_argument('--hid', type=int, default=192)
ap.add_argument('--drop', type=float, default=0.40)
ap.add_argument('--pool', type=int, default=32)
ap.add_argument('--embfrac', type=float, default=0.1)
ap.add_argument('--nref', type=int, default=8)     # reference titles for normalisation
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--dev', default='cuda:0')
ap.add_argument('--folds', type=str, default='0,1,2,3,4')
ap.add_argument('--tag', default='ce')
A = ap.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed)
DEV = A.dev

tr, te = load(); ntr, nte = len(tr), len(te); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
lex = pickle.load(open('artifacts/lex.pkl','rb'))
nn_idx = np.load('artifacts/nn_docs.npy')

# ---------------- vocabulary + PPMI/SVD initialisation ----------------
cnt = Counter()
for s in list(tr.title)+list(te.title)+list(tr.content)+list(te.content):
    cnt.update(low(s))
vocab = ['<pad>','<unk>'] + [w for w, c in cnt.most_common() if c >= 3]
wi = {w: i for i, w in enumerate(vocab)}
E0 = np.random.RandomState(A.seed).normal(0, .1, (len(vocab), 200)).astype(np.float32); E0[0] = 0
for w, i in wi.items():
    j = lex['vi'].get(w)
    if j is not None: E0[i] = lex['E'][j]
def enc(s, L):
    t = [wi.get(w, 1) for w in low(s)][:L]
    return t + [0]*(L-len(t))
print(f'vocab={len(vocab)} dev={DEV}', flush=True)

T_ALL = np.array([enc(s, A.tlen) for s in ALL.title], np.int64)
C_ALL = np.array([enc(s, A.clen) for s in ALL.content], np.int64)

# ---------------- hard-negative pool for every positive article ----------------
CACHE = f'artifacts/ce_negpool_{A.pool}.npz'
if os.path.exists(CACHE):
    z = np.load(CACHE, allow_pickle=True)
    NEG_T, NEG_OWNER = z['NEG_T'], z['NEG_OWNER']
else:
    freq = Counter()
    for c in list(tr.content)+list(te.content): freq.update(low(c))
    C2 = Corruptor2(list(tr.title)+list(te.title), list(tr.content)+list(te.content),
                    lex['ent'], lex['vocab'], lex['vi'], lex['E'], nn_idx, freq, seed=123)
    # a much larger, more diverse pool: the model saw only ~10 corruptions per
    # article before and memorised them by epoch 5
    base = [('replace', 4), ('foreign', 2), ('negdel', 1), ('neginsert', 1), ('multi', 2)]
    mult = max(1, A.pool // 10)
    MIX = [(op, k * mult) for op, k in base]
    titles, owners = [], []
    t0 = time.time()
    for i in np.where(y == 1)[0]:
        ti, co = tr.title[i], tr.content[i]
        seen = set()
        for op, k in MIX:
            for _ in range(k * 2):
                r = C2.gen(ti, co, op, doc_id=int(i))
                if r and r not in seen:
                    seen.add(r); titles.append(r); owners.append(i)
                if len(seen) >= sum(m[1] for m in MIX):
                    break
    NEG_T = np.array([enc(s, A.tlen) for s in titles], np.int64)
    NEG_OWNER = np.array(owners)
    np.savez(CACHE, NEG_T=NEG_T, NEG_OWNER=NEG_OWNER)
    print(f'hard-negative pool {len(NEG_T)} in {time.time()-t0:.0f}s', flush=True)
by_owner = {}
for k, o in enumerate(NEG_OWNER):
    by_owner.setdefault(int(o), []).append(k)
print(f'negatif keras: {len(NEG_T)} untuk {len(by_owner)} artikel', flush=True)

grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros((ntr,1)), y, grp))
G = st.build(np.r_[np.ones(ntr,bool), np.zeros(nte,bool)], np.r_[y, np.full(nte,-1)])
BK = G.s_bucket.values[:ntr]
rng_ref = np.random.default_rng(7)
REF = rng_ref.choice(ntr, A.nref, replace=False)          # fixed reference headlines
REF_T = torch.tensor(T_ALL[REF]).to(DEV)

def score_rows(model, idx, bs=48):
    # returns raw score and article-normalised score (InfoNCE posterior vs references)
    model.eval(); raw, norm = [], []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = idx[i:i+bs]
            c = torch.tensor(C_ALL[b]).to(DEV)
            t = torch.tensor(T_ALL[b]).to(DEV)
            cm = c != 0
            hc = model.encode_content(c)
            s0 = model.score(t, hc, cm)
            K = A.nref
            hcx = hc.unsqueeze(1).expand(-1, K, -1, -1).reshape(len(b)*K, hc.size(1), hc.size(2))
            cmx = cm.unsqueeze(1).expand(-1, K, -1).reshape(len(b)*K, -1)
            tx = REF_T.unsqueeze(0).expand(len(b), -1, -1).reshape(len(b)*K, -1)
            sr = model.score(tx, hcx, cmx).view(len(b), K)
            raw.append(s0.float().cpu().numpy())
            norm.append((s0 - torch.logsumexp(sr, 1)).float().cpu().numpy())
    return np.concatenate(raw), np.concatenate(norm)

oof_raw = np.zeros(ntr); oof_norm = np.zeros(ntr)
te_raw = np.zeros(nte); te_norm = np.zeros(nte); nte_models = 0
folds = [int(x) for x in A.folds.split(',')]
for fi in folds:
    a, b = splits[fi]
    arts = [i for i in a if y[i] == 1 and i in by_owner]
    pool_titles = np.array([i for i in a])
    model = CrossEncoder(len(vocab), 200, A.hid, E0, A.drop).to(DEV)
    # lower LR on the embedding matrix: it is the largest tensor and drives
    # memorisation of specific entity names
    emb_p = list(model.emb.parameters())
    rest = [p_ for n_, p_ in model.named_parameters() if not n_.startswith('emb.')]
    opt = torch.optim.AdamW([{'params': rest, 'lr': A.lr},
                             {'params': emb_p, 'lr': A.lr * A.embfrac}], weight_decay=3e-5)
    steps = A.epochs * (len(arts)//A.bs + 2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [A.lr, A.lr*A.embfrac], total_steps=steps, pct_start=.15)
    rng = np.random.default_rng(A.seed + fi)
    t0 = time.time(); best = (-1, None, None, None, None)
    for ep in range(A.epochs):
        model.train(); order = rng.permutation(arts); tl = n = 0
        for i in range(0, len(order) - A.bs + 1, A.bs):
            bi = order[i:i+A.bs]
            Tb = np.zeros((len(bi), A.K, A.tlen), np.int64)
            for r, art in enumerate(bi):
                Tb[r, 0] = T_ALL[art]                            # positive
                pool = by_owner[art]
                nh = min(A.K - 3, len(pool))
                for j, k in enumerate(rng.choice(pool, nh, replace=False)):
                    Tb[r, 1+j] = NEG_T[k]                        # corruption negatives
                for j in range(1 + nh, A.K):                     # other-article headlines
                    Tb[r, j] = T_ALL[rng.choice(pool_titles)]
            T = torch.tensor(Tb).to(DEV)
            C = torch.tensor(C_ALL[bi]).to(DEV)
            s = model.forward_group(T, C)
            loss = F.cross_entropy(s, torch.zeros(len(bi), dtype=torch.long, device=DEV))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sch.step(); tl += loss.item()*len(bi); n += len(bi)
        vr, vn = score_rows(model, b)
        sm = BK[b] == 0
        auc_n = roc_auc_score(y[b], vn)
        auc_s = roc_auc_score(y[b][sm], vn[sm]) if len(set(y[b][sm])) > 1 else float('nan')
        print(f'  f{fi} ep{ep+1:02d} loss={tl/n:.4f} AUC={auc_n:.4f} singleton={auc_s:.4f} ({time.time()-t0:.0f}s)', flush=True)
        if auc_s > best[0]:
            best = (auc_s, vr, vn, ep, {k: v.detach().clone() for k, v in model.state_dict().items()})
    oof_raw[b], oof_norm[b] = best[1], best[2]
    print(f' FOLD{fi} best singleton AUC={best[0]:.4f} @ep{best[3]+1}', flush=True)
    model.load_state_dict(best[4])
    r_, n_ = score_rows(model, np.arange(ntr, ntr+nte))
    te_raw += r_; te_norm += n_; nte_models += 1
    np.save(f'artifacts/{A.tag}_oof_raw.npy', oof_raw)
    np.save(f'artifacts/{A.tag}_oof_norm.npy', oof_norm)
    np.save(f'artifacts/{A.tag}_te_raw.npy', te_raw/nte_models)
    np.save(f'artifacts/{A.tag}_te_norm.npy', te_norm/nte_models)

done = np.zeros(ntr, bool)
for fi in folds: done[splits[fi][1]] = True
sm = (BK == 0) & done
print(f'\n[{A.tag}] n={done.sum()}  AUC={roc_auc_score(y[done], oof_norm[done]):.4f}  '
      f'singleton AUC={roc_auc_score(y[sm], oof_norm[sm]):.4f}  '
      f'(raw singleton {roc_auc_score(y[sm], oof_raw[sm]):.4f})')
