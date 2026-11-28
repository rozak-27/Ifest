"""Learned hierarchical pooling over article/title observations.

Input statistics are pooled first over repeated versions of the same pairing,
then over the article. No observation is assigned a label by a rule.
"""
import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import load
from struct2 import nrm
from context_features import group_relative_features
from research_context import metrics


def hierarchy_features(frame):
    d=pd.DataFrame({"content":frame.content.map(nrm).to_numpy(),
                    "title":frame.title.map(nrm).to_numpy(),
                    "raw":(frame.title.str.contains("  ")|frame.content.str.contains("  ")).astype(float).to_numpy()})
    article=d.groupby("content",sort=False)
    pair=d.groupby(["content","title"],sort=False)
    f=pd.DataFrame(index=d.index)
    f["h_article_size"]=article.raw.transform("size")
    f["h_distinct_titles"]=article.title.transform("nunique")
    f["h_article_raw_sum"]=article.raw.transform("sum")
    f["h_pair_size"]=pair.raw.transform("size")
    f["h_pair_raw_sum"]=pair.raw.transform("sum")
    f["h_pair_raw_max"]=pair.raw.transform("max")
    f["h_pair_raw_mean"]=pair.raw.transform("mean")
    f["h_other_title_raw_sum"]=f.h_article_raw_sum-f.h_pair_raw_sum
    f["h_other_title_count"]=f.h_article_size-f.h_pair_size
    return f.astype(np.float32)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="research_v6/results/hierarchy")
    ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr,te],ignore_index=True)
    groups=pd.factorize(all_.content.map(nrm))[0]
    h=hierarchy_features(all_)
    raw=(tr.title.str.contains("  ")|tr.content.str.contains("  ")).to_numpy()
    clean=(h.h_article_size.to_numpy()[:n]==1)&~raw
    blocks=[]
    for name in ["X","A","C"]:
        a="X_train_real.parquet" if name=="X" else name+"_train.parquet"
        blocks.append(pd.concat([pd.read_parquet("artifacts/"+a),pd.read_parquet("artifacts/"+name+"_test.parquet")],ignore_index=True))
    base=pd.concat(blocks,axis=1)
    cx=pd.read_parquet("research_v6/results/context_discovery/context.parquet")
    lg=pd.read_parquet("research_v6/results/linguistic_discovery/linguistic.parquet")
    ft=pd.read_parquet("research_v6/results/fasttext/features.parquet").add_prefix("fast_")
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,groups[:n]))
    configs=[("baseline_hierarchy",pd.concat([base,h],axis=1)),
             ("semantic_hierarchy",pd.concat([base,lg,ft,h],axis=1)),
             ("context_hierarchy",pd.concat([base,cx,lg,ft,h],axis=1)),
             ("relative_hierarchy",pd.concat([group_relative_features(pd.concat([base,lg,ft],axis=1),groups),h],axis=1))]
    result={"phase":"discovery_historical_transductive_representation_cache","results":{}}
    for name,x in configs:
        p=np.full(n,np.nan); pt=np.zeros(len(te))
        for fi,(a,b) in enumerate(splits):
            model=lgb.LGBMClassifier(n_estimators=1500,learning_rate=.03,num_leaves=31,
                min_child_samples=25,reg_lambda=3.,colsample_bytree=.85,subsample=.8,
                subsample_freq=1,random_state=42,n_jobs=args.threads,verbosity=-1,
                deterministic=True,force_col_wise=True)
            with threadpool_limits(args.threads):
                model.fit(x.iloc[a],y[a]); p[b]=model.predict_proba(x.iloc[b])[:,1]
                pt+=model.predict_proba(x.iloc[n:])[:,1]/5
            print(name,"fold",fi,"AUC",round(roc_auc_score(y[b],p[b]),5),flush=True)
        score=metrics(y,p,splits,clean)
        result["results"][name]=score
        np.savez_compressed(out/(name+".npz"),oof=p,test=pt,y=y)
        (out/"metrics.json").write_text(json.dumps(result,indent=2))
        print("RESULT",name,json.dumps(score),flush=True)


if __name__=="__main__":
    main()
