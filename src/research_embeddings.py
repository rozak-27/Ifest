"""Compare newly trained subword/word vectors with historical PPMI features.

Discovery run only: embeddings fit all training text, excluding test text; final
confirmatory evaluation must additionally fit them within each training fold.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import load, low, build_entity_lexicon, build_idf
from feats import featurize
from feats2 import build as abbreviation_features
from struct2 import nrm
from research_context import metrics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="artifacts/research_embeddings")
    ap.add_argument("--kind",choices=["fasttext","word2vec"],default="fasttext")
    ap.add_argument("--epochs",type=int,default=15)
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args(); os.chdir(args.root)
    from gensim.models import FastText, Word2Vec
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr,te],ignore_index=True)
    groups=pd.factorize(all_.content.map(nrm))[0]
    raw=(tr.title.str.contains("  ")|tr.content.str.contains("  ")).to_numpy()
    sizes=pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()[:n]
    clean=(sizes==1)&~raw
    content=tr.drop_duplicates("content").content.tolist()
    docs=[low(s) for s in content+tr.drop_duplicates("title").title.tolist()]
    ent,_,_=build_entity_lexicon(content); idf,default=build_idf(content)
    kw=dict(vector_size=160,window=5,min_count=3,workers=args.threads,sg=1,
            negative=10,epochs=args.epochs,seed=42,sample=1e-4)
    t0=time.time()
    cls=FastText if args.kind=="fasttext" else Word2Vec
    if args.kind=="fasttext": kw.update(min_n=3,max_n=5,bucket=100000)
    print("TRAIN",args.kind,"documents",len(docs),"tokens",sum(map(len,docs)),flush=True)
    model=cls(sentences=docs,**kw)
    model.save(str(out/(args.kind+".model")))
    print("EMBEDDING TRAINED",round(time.time()-t0),flush=True)
    # Creating an OOV lookup does not update learned vectors or fit test text.
    vocab=sorted({w for s in all_.title.tolist()+all_.content.tolist() for w in low(s)})
    if args.kind=="word2vec": vocab=[w for w in vocab if w in model.wv]
    vi={w:i for i,w in enumerate(vocab)}
    vectors=np.asarray([model.wv.get_vector(w,norm=True) for w in vocab],np.float32)
    lex={"ent":ent,"vi":vi,"E":vectors,"vocab":vocab}
    with threadpool_limits(args.threads):
        new=pd.concat([featurize(all_.title,all_.content,lex,idf,default),
                       abbreviation_features(all_.title,all_.content,ent,vi,vectors,idf,default)],axis=1)
    new.to_parquet(out/"features.parquet",index=False)
    base=pd.concat([pd.concat([pd.read_parquet("artifacts/X_train_real.parquet"),pd.read_parquet("artifacts/X_test.parquet")],ignore_index=True),
                    pd.concat([pd.read_parquet("artifacts/A_train.parquet"),pd.read_parquet("artifacts/A_test.parquet")],ignore_index=True),
                    pd.concat([pd.read_parquet("artifacts/C_train.parquet"),pd.read_parquet("artifacts/C_test.parquet")],ignore_index=True)],axis=1)
    x=pd.concat([base,new.add_prefix("new_")],axis=1)
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,groups[:n]))
    oof=np.full(n,np.nan); pt=np.zeros(len(te))
    for fi,(a,b) in enumerate(splits):
        m=lgb.LGBMClassifier(n_estimators=1100,learning_rate=.03,num_leaves=31,
            min_child_samples=30,reg_lambda=3.,colsample_bytree=.75,subsample=.8,
            subsample_freq=1,random_state=42,n_jobs=args.threads,verbosity=-1,
            deterministic=True,force_col_wise=True)
        with threadpool_limits(args.threads):
            m.fit(x.iloc[a],y[a]); oof[b]=m.predict_proba(x.iloc[b])[:,1]
            pt+=m.predict_proba(x.iloc[n:])[:,1]/5
        print("fold",fi,"AUC",round(roc_auc_score(y[b],oof[b]),5),"elapsed",round(time.time()-t0),flush=True)
    score=metrics(y,oof,splits,clean)
    score.update(phase="discovery_training_text_embeddings_historical_baseline",args=vars(args))
    (out/"metrics.json").write_text(json.dumps(score,indent=2))
    np.savez_compressed(out/"predictions.npz",oof=oof,test=pt,y=y)
    print("RESULT",json.dumps(score),flush=True)


if __name__=="__main__":
    main()
