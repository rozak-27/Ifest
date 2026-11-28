"""Article-grouped validation with representations fitted inside each fold.

No pretrained weights, external text, pseudo-label reconstruction, cached
supervised scores, or test-text fitting. Every fold starts from competition CSVs.
Outputs retain probability predictions and provenance for later notebook assembly.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from common import load, build_entity_lexicon, build_idf, train_svd_embeddings
from feats import featurize
from feats2 import build as abbreviation_features
from charfeat import char_feats
from struct2 import nrm
from context_features import contextual_features, group_relative_features
from research_context import metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_representation(frame, dimensions, seed):
    # Repeated articles do not get disproportionate weight in the language
    # representation. Neither evaluation text nor evaluation labels enter here.
    content = frame.drop_duplicates("content").content.tolist()
    titles = frame.drop_duplicates("title").title.tolist()
    ent, ratios, counts = build_entity_lexicon(content)
    idf, default = build_idf(content)
    vocab, vi, embedding = train_svd_embeddings(content+titles, dim=dimensions, seed=seed)
    return {"ent":ent,"vi":vi,"E":embedding.astype(np.float32),"vocab":vocab}, idf, default


def transform(frame, lex, idf, default, use_context=True):
    semantic = featurize(frame.title, frame.content, lex, idf, default)
    abbrev = abbreviation_features(frame.title,frame.content,lex["ent"],lex["vi"],lex["E"],idf,default)
    character = char_feats(frame.title,frame.content)
    blocks=[semantic,abbrev,character]
    if use_context:
        blocks.append(contextual_features(frame.title,frame.content,lex["ent"],idf,default))
    return pd.concat(blocks,axis=1).reset_index(drop=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="artifacts/research_inductive")
    ap.add_argument("--folds",default="0,1,2,3,4")
    ap.add_argument("--dim",type=int,default=160)
    ap.add_argument("--trees",type=int,default=1200)
    ap.add_argument("--leaves",type=int,default=31)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--no-context",action="store_true")
    ap.add_argument("--no-peer",action="store_true")
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    groups=pd.factorize(tr.content.map(nrm))[0]
    all_=pd.concat([tr[["title","content"]],te[["title","content"]]],ignore_index=True)
    all_groups=pd.factorize(all_.content.map(nrm))[0]
    sizes=pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    raw=(tr.title.str.contains("  ")|tr.content.str.contains("  ")).to_numpy()
    clean=(sizes==1)&~raw
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=args.seed).split(tr,y,groups))
    selected=[int(x) for x in args.folds.split(",")]
    manifest={"phase":"outer_fold_training_only_representation",
              "args":vars(args),"train_sha256":digest("data/train.csv"),
              "test_sha256":digest("data/test.csv"),
              "source_sha256":{p.name:digest(p) for p in Path(__file__).parent.glob("*.py")},
              "versions":{p:importlib.metadata.version(p) for p in ["numpy","pandas","scipy","scikit-learn","lightgbm"]},
              "folds":{}}
    t0=time.time()
    for fi in selected:
        a,b=splits[fi]
        assert not np.isin(groups[a],groups[b]).any()
        target=out/f"fold{fi}.npz"
        if target.exists():
            print("existing completed fold",fi,"kept",flush=True)
            continue
        ftime=time.time()
        print("FIT REPRESENTATION",fi,"training rows",len(a),"validation rows",len(b),flush=True)
        with threadpool_limits(args.threads):
            lex,idf,default=make_representation(tr.iloc[a],args.dim,args.seed)
            print("REPRESENTATION",fi,"vocabulary",len(lex["vi"]),"seconds",round(time.time()-ftime),flush=True)
            # Evaluate all input rows with a fold-fitted representation. Training
            # peers below are built strictly from training-partition text.
            features=transform(all_,lex,idf,default,not args.no_context)
        cache=out/f"features_fold{fi}.parquet"
        features.to_parquet(cache,index=False)
        if args.no_peer:
            xa=features.iloc[a].reset_index(drop=True)
            xb=features.iloc[b].reset_index(drop=True)
            xt=features.iloc[n:].reset_index(drop=True)
        else:
            xa=group_relative_features(features.iloc[a].reset_index(drop=True),groups[a])
            xb=group_relative_features(features.iloc[b].reset_index(drop=True),groups[b])
            # At prediction time, training text can serve as an unlabelled
            # reference. Its labels are not transferred to evaluation rows.
            xt=group_relative_features(features,all_groups).iloc[n:].reset_index(drop=True)
        predictions=[]; predictions_t=[]
        for offset in (0,101):
            model=lgb.LGBMClassifier(n_estimators=args.trees,learning_rate=.03,num_leaves=args.leaves,
                min_child_samples=30,reg_lambda=3.,colsample_bytree=.75,subsample=.8,
                subsample_freq=1,random_state=args.seed+offset,n_jobs=args.threads,
                verbosity=-1,deterministic=True,force_col_wise=True)
            with threadpool_limits(args.threads):
                model.fit(xa,y[a])
                predictions.append(model.predict_proba(xb)[:,1])
                predictions_t.append(model.predict_proba(xt)[:,1])
            model.booster_.save_model(str(out/f"model_fold{fi}_seed{offset}.txt"))
        p=np.mean(predictions,axis=0); pt=np.mean(predictions_t,axis=0)
        np.savez_compressed(target,valid=b,train=a,p=p,test=pt,y=y[b])
        stats={"auc":float(roc_auc_score(y[b],p)),
               "clean_singleton_auc":float(roc_auc_score(y[b][clean[b]],p[clean[b]])),
               "seconds":time.time()-ftime,"n_features":xa.shape[1],
               "n_training_rows":len(a),"n_validation_rows":len(b),
               "training_ids_sha256":hashlib.sha256(tr.id.iloc[a].str.cat(sep="\n").encode()).hexdigest()}
        manifest["folds"][str(fi)]=stats
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print("FOLD RESULT",fi,json.dumps(stats),flush=True)
    available=sorted(out.glob("fold[0-4].npz"))
    if len(available)==5:
        oof=np.full(n,np.nan); test=[]
        for path in available:
            z=np.load(path); oof[z["valid"]]=z["p"]; test.append(z["test"])
        assert np.isfinite(oof).all()
        score=metrics(y,oof,splits,clean)
        score["caveat"]="Threshold cross-fitting is secondary analysis; confirm settings on an untouched grouped holdout."
        (out/"metrics.json").write_text(json.dumps(score,indent=2))
        np.savez_compressed(out/"predictions.npz",oof=oof,test=np.mean(test,axis=0),y=y,groups=groups)
        print("RESULT",json.dumps(score),"elapsed",round(time.time()-t0),flush=True)


if __name__=="__main__":
    main()
