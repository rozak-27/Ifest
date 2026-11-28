"""Discovery ablations of contextual evidence and learned group comparisons.

Historical semantic caches are used only for a controlled discovery comparison.
Confirmatory runs must rebuild representations inside each outer training fold.
No previous OOF model scores, label propagation, or deterministic decoding.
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
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from common import load, build_entity_lexicon, build_idf
from struct2 import nrm
from context_features import contextual_features, group_relative_features


def threshold_scores(y,p,thresholds):
    """Exact binary Macro F1 at many thresholds, with ties handled as p > t."""
    order=np.argsort(p,kind="stable")
    sorted_p=np.asarray(p)[order]
    sorted_y=np.asarray(y)[order]
    cumulative_pos=np.r_[0,np.cumsum(sorted_y==1)]
    cumulative_neg=np.r_[0,np.cumsum(sorted_y==0)]
    cut=np.searchsorted(sorted_p,thresholds,side="right")
    tn=cumulative_neg[cut]; fn=cumulative_pos[cut]
    tp=cumulative_pos[-1]-fn; fp=cumulative_neg[-1]-tn
    negative=np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tn,dtype=float),where=(2*tn+fp+fn)>0)
    positive=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float),where=(2*tp+fp+fn)>0)
    return .5*(negative+positive)


def metrics(y, p, splits, clean_singleton):
    thresholds = np.linspace(.05,.99,189)
    pred = np.zeros(len(y),int)
    chosen = []
    for a,b in splits:
        scores = threshold_scores(y[a],p[a],thresholds)
        t = thresholds[int(np.argmax(scores))]
        pred[b] = p[b]>t; chosen.append(float(t))
    return {"macro_f1_crossfit_threshold":float(f1_score(y,pred,average="macro")),
            "auc":float(roc_auc_score(y,p)),
            "clean_singleton_auc":float(roc_auc_score(y[clean_singleton],p[clean_singleton])),
            "confusion_matrix_labels_0_1":confusion_matrix(y,pred,labels=[0,1]).tolist(),
            "thresholds":chosen, "errors":int(np.sum(pred!=y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="artifacts/research_context")
    ap.add_argument("--trees",type=int,default=1100)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--block",choices=["context","linguistic"],default="context")
    ap.add_argument("--skip-baselines",action="store_true")
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr[["title","content"]],te[["title","content"]]],ignore_index=True)
    groups=pd.factorize(all_.content.map(nrm))[0]
    sem=pd.concat([pd.concat([pd.read_parquet("artifacts/X_train_real.parquet"),pd.read_parquet("artifacts/X_test.parquet")],ignore_index=True),
                   pd.concat([pd.read_parquet("artifacts/A_train.parquet"),pd.read_parquet("artifacts/A_test.parquet")],ignore_index=True)],axis=1)
    char=pd.concat([pd.read_parquet("artifacts/C_train.parquet"),pd.read_parquet("artifacts/C_test.parquet")],ignore_index=True)
    sizes=pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    clean=(sizes[:n]==1)&(char.dbl_any.to_numpy()[:n]==0)
    ent,_,_=build_entity_lexicon(tr.content)
    idf,default=build_idf(tr.content)
    path=out/(args.block+".parquet")
    t0=time.time()
    if path.exists():
        ctx=pd.read_parquet(path)
        assert len(ctx)==len(all_)
    else:
        if args.block=="linguistic":
            from linguistic_features import linguistic_features
            ctx=linguistic_features(all_.title,all_.content,idf,default,verbose=True)
        else:
            ctx=contextual_features(all_.title,all_.content,ent,idf,default,verbose=True)
        ctx.to_parquet(path,index=False)
    print("context shape",ctx.shape,"elapsed",round(time.time()-t0),flush=True)
    base=pd.concat([sem,char],axis=1)
    expanded=pd.concat([base,ctx],axis=1)
    configs=[("independent_base",base,False),("independent_context",expanded,False),
             ("group_base",base,True),("group_context",expanded,True)]
    if args.skip_baselines:
        configs=[c for c in configs if not c[0].endswith("base")]
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=args.seed).split(tr,y,groups[:n]))
    result={"phase":"discovery_historical_transductive_representation_cache", "args":vars(args),
            "train_sha256":hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest(),"results":{}}
    for name,frame,relative in configs:
        x=group_relative_features(frame,groups) if relative else frame
        oof=np.full(n,np.nan); testp=np.zeros(len(te))
        for fi,(a,b) in enumerate(splits):
            assert not np.isin(groups[a],groups[b]).any()
            model=lgb.LGBMClassifier(n_estimators=args.trees,learning_rate=.03,num_leaves=31,
                min_child_samples=30,reg_lambda=3.,colsample_bytree=.75,subsample=.8,
                subsample_freq=1,random_state=42,n_jobs=args.threads,verbosity=-1,
                deterministic=True,force_col_wise=True)
            with threadpool_limits(args.threads):
                model.fit(x.iloc[a],y[a])
                oof[b]=model.predict_proba(x.iloc[b])[:,1]
                testp+=model.predict_proba(x.iloc[n:])[:,1]/len(splits)
            print(name,"fold",fi,"AUC",round(roc_auc_score(y[b],oof[b]),5),
                  "elapsed",round(time.time()-t0),flush=True)
        score=metrics(y,oof,splits,clean)
        result["results"][name]=score
        np.savez_compressed(out/(name+".npz"),oof=oof,test=testp,y=y,groups=groups)
        pd.Series(model.feature_importances_,index=x.columns).sort_values(ascending=False).to_csv(out/(name+"_importance.csv"))
        (out/"metrics.json").write_text(json.dumps(result,indent=2))
        print("RESULT",name,json.dumps(score),flush=True)


if __name__=="__main__":
    main()
