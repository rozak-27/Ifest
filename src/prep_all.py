"""One-shot prep: features for train/test, group+char features, and augmentation
generated from the UNRESOLVED positives so it matches the bucket the model must solve."""
import sys, os, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from collections import Counter
from common import load, build_idf, low
from feats import featurize
from charfeat import char_feats
import groupfeat
from corrupt2 import Corruptor2

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tr, te = load(); ntr = len(tr)
lex = pickle.load(open('artifacts/lex.pkl', 'rb'))
A = pd.concat([tr[['title', 'content']], te[['title', 'content']]], ignore_index=True)
idf, DEF = build_idf(list(tr.content) + list(te.content))

t0 = time.time()
G = groupfeat.build(A); C = char_feats(A.title, A.content)
G.iloc[:ntr].reset_index(drop=True).to_parquet('artifacts/G_train.parquet')
G.iloc[ntr:].reset_index(drop=True).to_parquet('artifacts/G_test.parquet')
C.iloc[:ntr].reset_index(drop=True).to_parquet('artifacts/C_train.parquet')
C.iloc[ntr:].reset_index(drop=True).to_parquet('artifacts/C_test.parquet')
if not os.path.exists('artifacts/X_test.parquet'):
    featurize(te.title, te.content, lex, idf, DEF).to_parquet('artifacts/X_test.parquet')
print(f'features {time.time()-t0:.0f}s', flush=True)

# ---- targeted augmentation from unresolved positives ----
rule = G.iloc[:ntr].g_rule.values
y = tr.label.values
unres_pos = np.where((rule == -1) & (y == 1))[0]
print(f'unresolved positives available as corruption sources: {len(unres_pos)}', flush=True)
nn = np.load('artifacts/nn_docs.npy')
freq = Counter()
for c in list(tr.content) + list(te.content):
    freq.update(low(c))
Cor = Corruptor2(list(tr.title) + list(te.title), list(tr.content) + list(te.content),
                 lex['ent'], lex['vocab'], lex['vi'], lex['E'], nn, freq, seed=7)
CAP = {'replace': 8, 'foreign': 4, 'negdel': 2, 'neginsert': 3, 'multi': 3}
TGT = {'replace': .561, 'foreign': .251, 'negdel': .118, 'multi': .045, 'neginsert': .027}
pools = {o: [] for o in CAP}
t0 = time.time()
for di in unres_pos:
    ti, co = tr.title[di], tr.content[di]
    for op, cap in CAP.items():
        seen = set()
        for _ in range(cap * 2):
            r = Cor.gen(ti, co, op, doc_id=int(di))
            if r and r not in seen:
                seen.add(r); pools[op].append((r, co, int(di)))
            if len(seen) >= cap:
                break
print('pools', {o: len(v) for o, v in pools.items()}, f'{time.time()-t0:.0f}s', flush=True)
TOTAL = 60000; rng = np.random.default_rng(7); rows = []
for op, fr in TGT.items():
    need = int(TOTAL * fr); P = pools[op]
    if not P: continue
    for k in rng.choice(len(P), need, replace=need > len(P)):
        rows.append((P[k][0], P[k][1], 0, P[k][2], op))
aug = pd.DataFrame(rows, columns=['title', 'content', 'label', 'src', 'op'])
aug.to_parquet('artifacts/aug3.parquet')
t0 = time.time()
featurize(aug.title, aug.content, lex, idf, DEF).to_parquet('artifacts/X_aug3.parquet')
# synthetic rows inherit the provenance of their (clean, twin-less) source article
char_feats(aug.title, aug.content).to_parquet('artifacts/C_aug3.parquet')
print(f'aug {len(aug)} featurised {time.time()-t0:.0f}s', flush=True)
