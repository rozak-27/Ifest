"""Fold-fitted sparse lexical evidence models as complementary baselines."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from common import load, STOP, NEGATORS
from context_features import tokens
from struct2 import nrm
from research_context import metrics


def evidence_document(title, content):
    tw=tokens(title); cw=tokens(content)
    pos=defaultdict(list)
    for i,w in enumerate(cw): pos[w].append(i)
    tset=set(tw); emitted=[]
    for i,w in enumerate(tw):
        if w in STOP: continue
        if w in pos:
            state="lead" if pos[w][0]<60 else "tail"
        else:
            state="absent"
        emitted.extend(["word_"+w,"state_"+state+"_"+w])
        for r in pos.get(w,[])[:4]:
            for j in range(max(0,r-3),min(len(cw),r+4)):
                if j==r or cw[j] in STOP: continue
                direction="before" if j<r else "after"
                emitted.append("aligned_"+direction+"_"+w+"_"+cw[j])
        if i+1<len(tw):
            nxt=tw[i+1]
            a,b=pos.get(w,[]),pos.get(nxt,[])
            near=any(0<q-p<=6 for p in a for q in b)
            emitted.append(("supported_pair_" if near else "unsupported_pair_")+w+"_"+nxt)
    # Unmentioned lead content can expose removal of the actual actor/negation.
    emitted.extend("unmentioned_"+w for w in cw[:60] if w not in tset and w not in STOP)
    for i,w in enumerate(cw):
        if w in NEGATORS:
            for q in cw[i+1:i+4]:
                if q in tset:
                    emitted.append(("shared_negation_" if w in tset else "lost_negation_")+q)
    return " ".join(emitted)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="artifacts/research_sparse")
    ap.add_argument("--threads",type=int,default=3)
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr,te],ignore_index=True)
    groups=pd.factorize(tr.content.map(nrm))[0]
    allgroups=pd.factorize(all_.content.map(nrm))[0]
    sizes=pd.Series(allgroups).map(pd.Series(allgroups).value_counts()).to_numpy()[:n]
    clean=(sizes==1)&~(tr.title.str.contains("  ")|tr.content.str.contains("  ")).to_numpy()
    titles=all_.title.map(lambda s:" ".join(tokens(s))).to_numpy()
    docs=np.array([evidence_document(t,c) for t,c in zip(all_.title,all_.content)])
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,groups))
    configs=[("lexical_C1",1.,False),("lexical_C10",10.,False),("lexical_char_C3",3.,True)]
    result={"phase":"training_fold_fitted_sparse_baseline","results":{}}
    t0=time.time()
    for name,cval,withchar in configs:
        oof=np.full(n,np.nan); testp=np.zeros(len(te))
        for fi,(a,b) in enumerate(splits):
            vector=TfidfVectorizer(min_df=2,max_features=220000,sublinear_tf=True,dtype=np.float32,
                                   token_pattern=r"(?u)\b\w+\b")
            xa=vector.fit_transform(docs[a]); xb=vector.transform(docs[b]); xt=vector.transform(docs[n:])
            if withchar:
                cv=TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,max_features=150000,
                                   sublinear_tf=True,dtype=np.float32)
                xa=sparse.hstack([xa,cv.fit_transform(titles[a])],format="csr")
                xb=sparse.hstack([xb,cv.transform(titles[b])],format="csr")
                xt=sparse.hstack([xt,cv.transform(titles[n:])],format="csr")
            model=LogisticRegression(C=cval,solver="liblinear",max_iter=1000,random_state=42)
            with threadpool_limits(args.threads):
                model.fit(xa,y[a]); oof[b]=model.predict_proba(xb)[:,1]
                testp+=model.predict_proba(xt)[:,1]/len(splits)
            print(name,"fold",fi,"auc",round(roc_auc_score(y[b],oof[b]),5),
                  "elapsed",round(time.time()-t0),flush=True)
        score=metrics(y,oof,splits,clean)
        result["results"][name]=score
        np.savez_compressed(out/(name+".npz"),oof=oof,test=testp,y=y)
        (out/"metrics.json").write_text(json.dumps(result,indent=2))
        print("RESULT",name,json.dumps(score),flush=True)


if __name__=="__main__":
    main()
