"""Conditional semantic experts for articles with no alternative headline.

Routing uses observable input structure, never an assumed label or class quota.
The discovery feature caches are explicitly not confirmatory validation inputs.
"""
import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import load
from struct2 import Struct
from research_context import metrics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="research_v6/results/specialists")
    ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr,te],ignore_index=True); st=Struct(all_.title,all_.content)
    blocks=[]
    for name in ["X","A","C"]:
        a="X_train_real.parquet" if name=="X" else name+"_train.parquet"
        blocks.append(pd.concat([pd.read_parquet("artifacts/"+a),pd.read_parquet("artifacts/"+name+"_test.parquet")],ignore_index=True))
    for p in ["research_v6/results/linguistic_discovery/linguistic.parquet",
              "research_v6/results/context_discovery/context.parquet"]:
        blocks.append(pd.read_parquet(p))
    fast=Path("research_v6/results/fasttext/features.parquet")
    if fast.exists(): blocks.append(pd.read_parquet(fast).add_prefix("fast_"))
    x=pd.concat(blocks,axis=1)
    clean=(st.gsz[:n]==1)&(st.raw[:n]==0)
    clean_test=(st.gsz[n:]==1)&(st.raw[n:]==0)
    singleton=st.gsz[:n]==1
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,st.gi[:n]))
    base=np.load("research_v6/results/context_discovery/group_context.npz")
    pair=np.load("research_v6/results/experts/pair_expert.npz")
    configs=[("singleton",singleton),("clean_singleton",clean),
             ("clean_all",st.raw[:n]==0),("all",np.ones(n,bool))]
    result={"phase":"discovery_historical_transductive_representation_cache","results":{},
            "fasttext_included":fast.exists()}
    for name,eligible in configs:
        pred=np.zeros(n); pt=np.zeros(len(te))
        for fi,(a,b) in enumerate(splits):
            a=a[eligible[a]]
            model=lgb.LGBMClassifier(n_estimators=1000,learning_rate=.025,num_leaves=15,
                min_child_samples=25,reg_lambda=10.,colsample_bytree=.85,subsample=.8,
                subsample_freq=1,random_state=42,n_jobs=args.threads,verbosity=-1,
                deterministic=True,force_col_wise=True)
            with threadpool_limits(args.threads):
                model.fit(x.iloc[a],y[a]); pred[b]=model.predict_proba(x.iloc[b])[:,1]
                pt+=model.predict_proba(x.iloc[n:])[:,1]/5
            print(name,"fold",fi,"train",len(a),"clean AUC",round(roc_auc_score(y[b][clean[b]],pred[b][clean[b]]),5),flush=True)
        # Preserve the group expert's predictions outside the routed slice.
        p=base["oof"].copy(); t=base["test"].copy(); p[clean]=pred[clean]; t[clean_test]=pt[clean_test]
        for mode,weight in [("none",0.),("linear",.5),("logit",1.)]:
            pp=p.copy(); tt=t.copy()
            for target,rank in [(pp,pair["oof"]),(tt,pair["test"])]:
                known=np.isfinite(rank)
                if mode=="linear": target[known]=(1-weight)*target[known]+weight*rank[known]
                elif mode=="logit":
                    target[known]=expit(logit(np.clip(target[known],1e-5,1-1e-5))+
                                        weight*logit(np.clip(rank[known],1e-5,1-1e-5)))
            tag=name+"_"+mode
            score=metrics(y,pp,splits,clean)
            result["results"][tag]=score
            np.savez_compressed(out/(tag+".npz"),oof=pp,test=tt,y=y,specialist=pred)
            (out/"metrics.json").write_text(json.dumps(result,indent=2))
            print("RESULT",tag,json.dumps(score),flush=True)


if __name__=="__main__":
    main()
