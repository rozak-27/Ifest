"""Evaluate a semantic expert plus a learned, antisymmetric title comparator.

There are no deterministic label overrides or fixed numbers of negatives per
group. This discovery experiment uses previously recorded representation caches.
"""
import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import load,build_idf,build_entity_lexicon
from struct2 import Struct
from pairwise import diff_feats,make_pairs
from research_context import metrics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="research_v6/results/experts")
    ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr[["title","content"]],te[["title","content"]]],ignore_index=True)
    st=Struct(all_.title,all_.content)
    blocks=[]
    for name in ["X","A","C"]:
        name_train="X_train_real.parquet" if name=="X" else name+"_train.parquet"
        blocks.append(pd.concat([pd.read_parquet("artifacts/"+name_train),pd.read_parquet("artifacts/"+name+"_test.parquet")],ignore_index=True))
    for p in ["research_v6/results/context_discovery/context.parquet",
              "research_v6/results/linguistic_discovery/linguistic.parquet"]:
        blocks.append(pd.read_parquet(p))
    features=pd.concat(blocks,axis=1)
    idf,default=build_idf(tr.content); ent,_,_=build_entity_lexicon(tr.content)
    pairs=[]
    for g,ids in st.members.items():
        reps={}
        for i in ids: reps.setdefault(st.nt[i],i)
        for i in reps.values():
            for j in reps.values():
                if i!=j: pairs.append((i,j,g))
    pairs=np.asarray(pairs,dtype=int)
    ds=[diff_feats(all_.title[i],all_.title[j],all_.content[i],idf,default,ent) for i,j,g in pairs]
    xp=make_pairs(features.iloc[pairs[:,0]],features.iloc[pairs[:,1]],ds)
    is_real=(pairs[:,0]<n)&(pairs[:,1]<n)
    idx=np.flatnonzero(is_real)
    is_real[idx]=y[pairs[idx,0]]!=y[pairs[idx,1]]
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,st.gi[:n]))
    oof=np.full(len(pairs),np.nan); test=np.zeros(len(pairs))
    for fi,(a,b) in enumerate(splits):
        visible=np.unique(st.gi[a]); heldout=np.unique(st.gi[b])
        trainpair=np.flatnonzero(is_real&np.isin(pairs[:,2],visible))
        valpair=np.flatnonzero(np.isin(pairs[:,2],heldout))
        assert not np.isin(pairs[trainpair,2],heldout).any()
        model=lgb.LGBMClassifier(n_estimators=700,learning_rate=.035,num_leaves=15,
            min_child_samples=12,reg_lambda=5.,colsample_bytree=.8,subsample=.9,
            subsample_freq=1,random_state=42,n_jobs=args.threads,verbosity=-1,
            deterministic=True,force_col_wise=True)
        with threadpool_limits(args.threads):
            model.fit(xp.iloc[trainpair],y[pairs[trainpair,0]])
            oof[valpair]=model.predict_proba(xp.iloc[valpair])[:,1]
            test+=model.predict_proba(xp)[:,1]/5
        print("pair expert fold",fi,"training comparisons",len(trainpair),flush=True)
    reverse={(int(i),int(j)):k for k,(i,j,_) in enumerate(pairs)}
    def to_rows(scores):
        byrow={}
        for k,(i,j,_) in enumerate(pairs):
            if not np.isfinite(scores[k]): continue
            r=reverse[(int(j),int(i))]
            p=.5*(scores[k]+1-scores[r])
            byrow.setdefault(i,[]).append(p)
        outp=np.full(len(all_),np.nan)
        for g,ids in st.members.items():
            score={st.nt[i]:np.mean(byrow[i]) for i in ids if i in byrow}
            for i in ids:
                if st.nt[i] in score: outp[i]=score[st.nt[i]]
        return outp
    pairp=to_rows(oof)[:n]; pairte=to_rows(test)[n:]
    np.savez_compressed(out/"pair_expert.npz",oof=pairp,test=pairte)
    base_dir=Path("research_v6/results")
    models={
        "plain":("context_discovery/independent_base.npz","context_discovery/group_context.npz"),
        "linguistic":("linguistic_discovery/independent_context.npz","context_discovery/group_context.npz"),
    }
    if (base_dir/"fasttext/predictions.npz").exists():
        models["fasttext"]=("fasttext/predictions.npz","context_discovery/group_context.npz")
    clean=(st.gsz[:n]==1)&(st.raw[:n]==0)
    result={"phase":"discovery_historical_transductive_representation_cache","results":{}}
    for name,(ind_path,group_path) in models.items():
        ind=np.load(base_dir/ind_path); group=np.load(base_dir/group_path)
        base=np.where(st.gsz[:n]==1,ind["oof"],group["oof"])
        bt=np.where(st.gsz[n:]==1,ind["test"],group["test"])
        for mode,weight in [("linear",0.),("linear",.5),("linear",.85),("logit",.5),("logit",1.),("logit",2.)]:
            p=base.copy(); pt=bt.copy()
            for target,rank in [(p,pairp),(pt,pairte)]:
                known=np.isfinite(rank)
                if mode=="linear":
                    target[known]=(1-weight)*target[known]+weight*rank[known]
                else:
                    target[known]=expit(logit(np.clip(target[known],1e-5,1-1e-5))+
                                        weight*logit(np.clip(rank[known],1e-5,1-1e-5)))
            tag=f"{name}_{mode}_{weight}"
            score=metrics(y,p,splits,clean)
            result["results"][tag]=score
            np.savez_compressed(out/(tag+".npz"),oof=p,test=pt,y=y)
            (out/"metrics.json").write_text(json.dumps(result,indent=2))
            print("RESULT",tag,json.dumps(score),flush=True)


if __name__=="__main__":
    main()
