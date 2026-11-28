"""Controlled pair-ranking experiments using historical representation caches.

These are discovery results, not confirmatory CV: historical text representations
were fitted on train+test. No repair/stack scores or inferred labels are used.
Synthetic examples are excluded by their source article's validation group.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from common import load, build_idf
from pairwise import diff_feats, flip_diff, make_pairs
from struct2 import nrm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="artifacts/research_pair")
    ap.add_argument("--nsyn", type=int, default=20000)
    ap.add_argument("--trees", type=int, default=900)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    os.chdir(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, _ = load()
    y = tr.label.to_numpy()
    grp = pd.factorize(tr.content.map(nrm))[0]
    nt = tr.title.map(nrm).to_numpy()
    sem = pd.concat([pd.read_parquet("artifacts/X_train_real.parquet"),
                     pd.read_parquet("artifacts/A_train.parquet")], axis=1)
    chars = pd.read_parquet("artifacts/C_train.parquet")
    aug = pd.read_parquet("artifacts/aug3.parquet")
    sema = pd.concat([pd.read_parquet("artifacts/X_aug3.parquet"),
                      pd.read_parquet("artifacts/A_aug3.parquet")], axis=1)[sem.columns]
    ca = pd.read_parquet("artifacts/C_aug3.parquet")
    # IDF for this experiment is fitted on training text; semantic caches remain
    # historical, as explicitly recorded in the result metadata.
    idf, default = build_idf(tr.content.tolist())
    from common import build_entity_lexicon
    ent, _, _ = build_entity_lexicon(tr.content)
    pick = np.random.default_rng(42).choice(len(aug), min(args.nsyn, len(aug)), replace=False)
    src = aug.src.to_numpy()[pick].astype(int)
    assert np.all(y[src] == 1)
    t0 = time.time()
    syn_d = [diff_feats(tr.title.iloc[i], aug.title.iloc[k], tr.content.iloc[i],
                        idf, default, ent) for i, k in zip(src, pick)]
    ra, rb, rg, yr, real_d = [], [], [], [], []
    for g, ids in pd.Series(np.arange(len(tr))).groupby(grp):
        ids = ids.tolist()
        for i in ids:
            for j in ids:
                if i != j and nt[i] != nt[j] and y[i] != y[j]:
                    ra.append(i); rb.append(j); rg.append(g); yr.append(y[i])
                    real_d.append(diff_feats(tr.title.iloc[i], tr.title.iloc[j],
                                             tr.content.iloc[i], idf, default, ent))
    ra, rb, rg, yr = map(np.asarray, (ra, rb, rg, yr))
    print(f"Real comparisons={len(yr)}, groups={len(set(rg))}, synthetic={len(src)*2}, "
          f"feature time={time.time()-t0:.1f}s", flush=True)
    splits = list(GroupKFold(5).split(ra, yr, rg))
    configs = [("historical_flip", False, False), ("corrected_flip", True, False),
               ("corrected_with_chars", True, True), ("real_only_chars", True, True)]
    result = {
        "phase": "discovery_historical_transductive_representation_cache",
        "args": vars(args), "n_comparisons": len(yr), "n_groups": len(set(rg)),
        "train_sha256": hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest(),
        "results": {},
    }
    for name, fixed, use_chars in configs:
        f = pd.concat([sem, chars], axis=1) if use_chars else sem
        fa = pd.concat([sema, ca], axis=1) if use_chars else sema
        if fixed:
            rev = [flip_diff(d) for d in syn_d]
        else:
            rev = [{k.replace("A", "#").replace("B", "A").replace("#", "B"): v
                    for k, v in d.items()} for d in syn_d]
        xs = make_pairs(f.iloc[src], fa.iloc[pick], syn_d)
        xs2 = make_pairs(fa.iloc[pick], f.iloc[src], rev)[xs.columns]
        xs = pd.concat([xs, xs2], ignore_index=True)
        ys = np.r_[np.ones(len(src)), np.zeros(len(src))]
        gs = np.r_[grp[src], grp[src]]
        xr = make_pairs(f.iloc[ra], f.iloc[rb], real_d)[xs.columns]
        oof = np.full(len(yr), np.nan)
        for fi, (a, b) in enumerate(splits):
            blocked = np.unique(rg[b])
            sm = ~np.isin(gs, blocked)
            if name == "real_only_chars":
                sm[:] = False
            assert not np.isin(gs[sm], blocked).any()
            xt = pd.concat([xr.iloc[a], xs.loc[sm]], ignore_index=True)
            yt = np.r_[yr[a], ys[sm]]
            weights = np.r_[np.full(len(a), 5.0), np.ones(sm.sum())]
            model = lgb.LGBMClassifier(n_estimators=args.trees, learning_rate=.035,
                num_leaves=31, min_child_samples=25, reg_lambda=3.0,
                colsample_bytree=.8, subsample=.8, subsample_freq=1,
                random_state=42, verbosity=-1, n_jobs=args.threads,
                deterministic=True, force_col_wise=True)
            with threadpool_limits(args.threads):
                model.fit(xt, yt, sample_weight=weights)
                oof[b] = model.predict_proba(xr.iloc[b])[:, 1]
            print(name, "fold", fi, "accuracy", round(accuracy_score(yr[b], oof[b] > .5), 5),
                  "elapsed", round(time.time()-t0), flush=True)
        # A learned ranker is antisymmetrized algebraically, not decoded using
        # an assumed quota of positive/negative articles.
        lookup = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(ra, rb))}
        anti = np.array([.5 * (oof[k] + 1 - oof[lookup[(int(j), int(i))]])
                         for k, (i, j) in enumerate(zip(ra, rb))])
        metrics = {"auc": float(roc_auc_score(yr, oof)),
                   "accuracy": float(accuracy_score(yr, oof > .5)),
                   "antisymmetric_accuracy": float(accuracy_score(yr, anti > .5)),
                   "antisymmetric_auc": float(roc_auc_score(yr, anti)),
                   "errors": int(np.sum((anti > .5) != yr))}
        result["results"][name] = metrics
        np.savez_compressed(out / f"{name}.npz", p=oof, antisymmetric=anti,
                            y=yr, row_a=ra, row_b=rb, groups=rg)
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
        print("RESULT", name, json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
