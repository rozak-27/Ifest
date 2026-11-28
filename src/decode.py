"""Decoding comparison.

Probabilities in the singleton bucket pile up near 1.0, so a threshold is
unstable - a small shift flips many rows. The per-bucket negative RATES are
known precisely from train, so ranking within each bucket and marking the
expected number of negatives is far more robust than thresholding.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from common import load
from struct2 import Struct

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr, te = load(); ntr = len(tr); y = tr.label.values
ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
st = Struct(ALL.title.tolist(), ALL.content.tolist())
labels_all = np.r_[y, np.full(len(te), -1)]
BK = st.build(np.r_[np.ones(ntr,bool), np.zeros(len(te),bool)], labels_all).s_bucket.values
grp = st.gi[:ntr]
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros((ntr,1)), y, grp))
p = np.load('artifacts/p_oof_final.npy')
THS = np.arange(.02, .99, .01)

def thr_global(p, fit, ev):
    t = THS[int(np.argmax([f1_score(y[fit], (p[fit] > t).astype(int), average='macro') for t in THS]))]
    return (p[ev] > t).astype(int)

def thr_bucket(p, fit, ev):
    ks = [k for k in np.unique(BK[:ntr]) if (BK[fit]==k).sum() >= 30 and len(set(y[fit[BK[fit]==k]])) > 1]
    g = THS[int(np.argmax([f1_score(y[fit], (p[fit] > t).astype(int), average='macro') for t in THS]))]
    cur = {k: g for k in ks}
    def sc(c, idx):
        pr = (p[idx] > g).astype(int)
        for k, t in c.items():
            m = BK[idx]==k; pr[m] = (p[idx][m] > t).astype(int)
        return pr
    best = f1_score(y[fit], sc(cur, fit), average='macro')
    for _ in range(3):
        for k in ks:
            for t in THS:
                c2 = dict(cur); c2[k] = t
                v = f1_score(y[fit], sc(c2, fit), average='macro')
                if v > best + 1e-6: best, cur = v, c2
    return sc(cur, ev)

def quota(p, fit, ev, alpha):
    """mark the alpha * (bucket negative rate) lowest-scoring rows in each bucket"""
    pred = np.ones(len(ev), int)
    for k in np.unique(BK[:ntr]):
        mf = BK[fit] == k
        if mf.sum() < 20: continue
        rate = 1 - y[fit[mf]].mean()
        me = np.where(BK[ev] == k)[0]
        if len(me) == 0: continue
        n = int(round(alpha * rate * len(me)))
        if n <= 0: continue
        order = me[np.argsort(p[ev][me])]
        pred[order[:n]] = 0
    return pred

def run(fn, name):
    pred = np.zeros(ntr, int)
    for a, b in splits: pred[b] = fn(p, a, b)
    print(f'{name:34s} macroF1={f1_score(y,pred,average="macro"):.4f}  negrate={1-pred.mean():.4f}')
    return f1_score(y, pred, average='macro')

run(thr_global, 'global threshold')
run(thr_bucket, 'per-bucket thresholds')
best = (0, None)
for al in [0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]:
    v = run(lambda p,a,b,al=al: quota(p,a,b,al), f'quota alpha={al}')
    if v > best[0]: best = (v, al)
print(f'\nbest quota alpha={best[1]} -> {best[0]:.4f}')
# alpha itself chosen nested
def quota_nested(p, fit, ev):
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=7).split(np.zeros((len(fit),1)), y[fit], grp[fit]))
    bs, ba = -1, 1.0
    for al in [0.6,0.8,0.9,1.0,1.1,1.25,1.5]:
        pr = np.zeros(len(fit), int)
        for ia, ib in inner: pr[ib] = quota(p, fit[ia], fit[ib], al)
        v = f1_score(y[fit], pr, average='macro')
        if v > bs: bs, ba = v, al
    return quota(p, fit, ev, ba)
run(quota_nested, 'quota (alpha chosen nested)')
