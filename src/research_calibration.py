"""Discovery of score-calibration errors using stored cross-fitted experts.

IMPORTANT: this is a second-stage discovery diagnostic. For an unbiased final
estimate, inner expert predictions must be rebuilt inside each outer fold.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load
from struct2 import Struct
from research_context import metrics


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=".")
    ap.add_argument("--out",default="research_v6/results/calibration")
    args=ap.parse_args(); os.chdir(args.root)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    tr,te=load(); n=len(tr); y=tr.label.to_numpy()
    all_=pd.concat([tr,te],ignore_index=True); st=Struct(all_.title,all_.content)
    clean=(st.gsz[:n]==1)&(st.raw[:n]==0)
    root=Path("research_v6/results")
    components={"independent":"context_discovery/independent_base.npz",
                "linguistic":"linguistic_discovery/independent_context.npz",
                "group":"context_discovery/group_context.npz",
                "pair":"experts/pair_expert.npz"}
    if (root/"fasttext/predictions.npz").exists():
        components["fasttext"]="fasttext/predictions.npz"
    f={}
    for name,path in components.items():
        z=np.load(root/path); p=np.r_[z["oof"],z["test"]]
        p=np.nan_to_num(p,nan=.5)
        f[name]=logit(np.clip(p,1e-5,1-1e-5))
    base=pd.DataFrame(f)
    context={"singleton":(st.gsz==1).astype(float),
             "alternative":(st.ntit>1).astype(float),
             "same_title_peers":((st.gsz>1)&(st.ntit==1)).astype(float),
             "raw":st.raw.astype(float)}
    x=pd.concat([base,pd.DataFrame(context)],axis=1)
    for cname,indicator in context.items():
        for name in components:
            x[name+"_in_"+cname]=base[name]*indicator
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,st.gi[:n]))
    result={"phase":"second_stage_discovery_not_nested_end_to_end","components":components,"results":{}}
    for cval in [.1,1.,10.]:
        p=np.full(n,np.nan); pt=np.zeros(len(te))
        for a,b in splits:
            m=make_pipeline(StandardScaler(),LogisticRegression(C=cval,max_iter=1000))
            m.fit(x.iloc[a],y[a]); p[b]=m.predict_proba(x.iloc[b])[:,1]
            pt+=m.predict_proba(x.iloc[n:])[:,1]/5
        score=metrics(y,p,splits,clean)
        tag="C"+str(cval)
        result["results"][tag]=score
        np.savez_compressed(out/(tag+".npz"),oof=p,test=pt,y=y)
        (out/"metrics.json").write_text(json.dumps(result,indent=2))
        print("RESULT",tag,json.dumps(score),flush=True)


if __name__=="__main__":
    main()
