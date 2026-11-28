"""Repair test - the corruption run backwards.

For each (title, content) we synthesise targeted repairs: swap each entity in
the title for one the article actually supports, and flip negation. A pairwise
model (trained on synthetic pairs only, so it uses no labels) then scores each
repair against the original title. A genuine title is beaten by nothing; a
corrupted one is beaten decisively by the repair that undoes the corruption.
"""
import sys, os, pickle, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from collections import Counter
from common import load, build_idf, toks, low, NEGATORS, STOP
from feats import featurize
from pairwise import diff_feats, make_pairs, flip_diff
import feats2

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def candidates(title, content, ent, vi, E, freq, kmax=14):
    w = toks(title); out = []
    spans, i = [], 0
    while i < len(w):
        if w[i].lower() in ent and w[i].lower() not in STOP:
            j = i + 1
            while j < len(w) and j - i < 2 and w[j].lower() in ent:
                j += 1
            spans.append((i, j)); i = j
        else:
            i += 1
    cw = toks(content); tset = {x.lower() for x in w}
    # entities the article actually talks about, earliest-first
    cent, seen = [], set()
    for p, x in enumerate(cw):
        xl = x.lower()
        if xl in ent and xl not in STOP and xl not in tset and xl not in seen:
            seen.add(xl); cent.append((p, xl))
    cent.sort(); top = [x for _, x in cent[:8]]
    for (a, b) in spans[:4]:
        old = " ".join(w[a:b])
        cands = list(top[:3])
        if E is not None:
            ws = [x for x in old.lower().split() if x in vi]
            if ws:
                v = E[[vi[x] for x in ws]].mean(0); v /= (np.linalg.norm(v) + 1e-9)
                s = E @ v; idx = np.argpartition(-s, 60)[:60]
                for k in idx[np.argsort(-s[idx])]:
                    tok = E_vocab[k]
                    if tok in ent and tok in tset: continue
                    if tok in ent and freq.get(tok, 0) >= 8 and tok != old.lower():
                        cands.append(tok)
                    if len(cands) >= 5: break
        for c in cands[:4]:
            nw = [c.capitalize()] if old[:1].isupper() else [c]
            out.append((" ".join(w[:a] + nw + w[b:]), "rep"))
    # negation repairs
    for i, t in enumerate(w):
        if t.lower() in NEGATORS:
            out.append((" ".join(w[:i] + w[i+1:]), "negdel"))
    if not any(t.lower() in NEGATORS for t in w):
        for i in range(1, min(len(w), 6)):
            if w[i].lower() not in ent and w[i].lower() not in STOP:
                out.append((" ".join(w[:i] + ["tak"] + w[i:]), "negins")); break
    seenc = set(); res = []
    for t, o in out:
        if t != title and t not in seenc:
            seenc.add(t); res.append((t, o))
        if len(res) >= kmax: break
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nsyn', type=int, default=60000); A = ap.parse_args()
    tr, te = load(); ntr = len(tr)
    ALL = pd.concat([tr[['title','content']], te[['title','content']]], ignore_index=True)
    lex = pickle.load(open('artifacts/lex.pkl','rb')); ent = lex['ent']
    E_vocab = lex['vocab']; globals()['E_vocab'] = E_vocab
    vi, E = lex['vi'], lex['E']
    idf, DEF = build_idf(list(tr.content)+list(te.content))
    import feats2
    MATCH = feats2.Matcher(lex['ent'], lex['vi'], lex['E'], idf, DEF)
    freq = Counter()
    for c in list(tr.content)+list(te.content): freq.update(low(c))
    S = pd.concat([pd.read_parquet('artifacts/X_train_real.parquet'),
                   pd.read_parquet('artifacts/X_test.parquet')], ignore_index=True)
    AB = pd.concat([pd.read_parquet('artifacts/A_train.parquet'),
                    pd.read_parquet('artifacts/A_test.parquet')], ignore_index=True)
    S = pd.concat([S, AB], axis=1)
    aug = pd.read_parquet('artifacts/aug3.parquet')
    Sa = pd.concat([pd.read_parquet('artifacts/X_aug3.parquet'),
                    pd.read_parquet('artifacts/A_aug3.parquet')], axis=1)[S.columns]

    # ---- label-free pairwise model: synthetic pairs only ----
    import lightgbm as lgb
    rng = np.random.default_rng(0)
    pick = rng.choice(len(aug), min(A.nsyn, len(aug)), replace=False)
    src = aug.src.values[pick].astype(int)
    t0 = time.time()
    dfs = [diff_feats(tr.title[i], aug.title.iloc[k], tr.content[i], idf, DEF, ent, MATCH) for i, k in zip(src, pick)]
    Xs = make_pairs(S.iloc[src], Sa.iloc[pick], dfs)
    flip = [flip_diff(d) for d in dfs]
    Xs2 = make_pairs(Sa.iloc[pick].reset_index(drop=True), S.iloc[src].reset_index(drop=True), flip)[Xs.columns]
    XT = pd.concat([Xs, Xs2], ignore_index=True); yT = np.r_[np.ones(len(Xs)), np.zeros(len(Xs2))]
    pm = lgb.LGBMClassifier(n_estimators=900, learning_rate=.04, num_leaves=63, min_child_samples=30,
                            subsample=.8, subsample_freq=1, colsample_bytree=.7, random_state=42, verbose=-1)
    pm.fit(XT, yT)
    print(f'label-free pairwise trained on {len(XT)} synthetic pairs  {time.time()-t0:.0f}s', flush=True)

    # ---- generate + score repairs ----
    t0 = time.time(); ctitles, owner, ops = [], [], []
    for i in range(len(ALL)):
        for t, o in candidates(ALL.title[i], ALL.content[i], ent, vi, E, freq):
            ctitles.append(t); owner.append(i); ops.append(o)
    owner = np.array(owner)
    print(f'{len(ctitles)} repair candidates for {len(ALL)} rows  {time.time()-t0:.0f}s', flush=True)
    t0 = time.time()
    conts = [ALL.content[i] for i in owner]
    Fc = pd.concat([featurize(ctitles, conts, lex, idf, DEF),
                    feats2.build(ctitles, conts, ent, vi, E, idf, DEF)], axis=1)[S.columns]
    print(f'featurised {time.time()-t0:.0f}s', flush=True)
    t0 = time.time()
    dp = [diff_feats(ctitles[k], ALL.title[owner[k]], ALL.content[owner[k]], idf, DEF, ent, MATCH)
          for k in range(len(ctitles))]
    Xc = make_pairs(Fc, S.iloc[owner], dp)[XT.columns]
    # predict_proba saturates at ~1.0 for BOTH classes here, destroying the
    # ordering. The raw margin (log-odds) keeps it.
    sc = pm.predict(Xc, raw_score=True)      # margin that the repair beats the original
    print(f'scored {time.time()-t0:.0f}s', flush=True)
    d = pd.DataFrame({'i': owner, 's': sc, 'op': ops})
    g = d.groupby('i')['s']
    R = pd.DataFrame({'rp_max': g.max(), 'rp_mean': g.mean(), 'rp_n': g.size(),
                      'rp_top3': g.apply(lambda s: s.nlargest(3).mean()),
                      'rp_frac_win': g.apply(lambda s: (s > 0).mean())})
    for o in ['rep', 'negdel', 'negins']:
        sub = d[d.op == o].groupby('i')['s'].max().rename(f'rp_{o}')
        R = R.join(sub)
    R = R.reindex(range(len(ALL))).fillna(0.0).astype(np.float32)
    R.iloc[:ntr].reset_index(drop=True).to_parquet('artifacts/R_train.parquet')
    R.iloc[ntr:].reset_index(drop=True).to_parquet('artifacts/R_test.parquet')
    y = tr.label.values
    from sklearn.metrics import roc_auc_score
    print('\nrepair-feature AUC on train (higher repair score => corrupted):')
    for c in R.columns:
        print(f'  {c:14s} {roc_auc_score(y, -R[c].values[:ntr]):.4f}')
