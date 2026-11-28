"""Transparent morphology, local polarity, and quantity-grounding features.

All resources are small explicit linguistic/arithmetic rules, not pretrained
models, external corpora, or per-example label overrides.
"""
from collections import defaultdict
from functools import lru_cache
import re

import numpy as np
import pandas as pd

from common import STOP, NEGATORS
from context_features import tokens, _pool


@lru_cache(maxsize=100000)
def forms(word):
    out={word}
    prefixes=("meng","meny","men","mem","me","peng","peny","pen","pem","pe", "ber","ter","per","di","ke","se")
    suffixes=("nya","lah","kah","kan","an","i","ku","mu")
    for suffix in suffixes:
        if word.endswith(suffix) and len(word)-len(suffix)>=4:
            out.add(word[:-len(suffix)])
    for stem in tuple(out):
        for prefix in prefixes:
            if stem.startswith(prefix) and len(stem)-len(prefix)>=4:
                rest=stem[len(prefix):]; out.add(rest)
                if prefix in ("meny","peny"): out.add("s"+rest)
                if prefix in ("men","pen") and rest[:1] in "aiueo": out.add("t"+rest)
                if prefix in ("mem","pem") and rest[:1] in "aiueo": out.add("p"+rest)
                if prefix in ("meng","peng") and rest[:1] in "aiueo": out.add("k"+rest)
    return frozenset(out)


SMALL={"nol":0,"satu":1,"dua":2,"tiga":3,"empat":4,"lima":5,"enam":6,
       "tujuh":7,"delapan":8,"sembilan":9,"sepuluh":10,"sebelas":11,
       "seratus":100,"seribu":1000}
SCALE={"ribu":1000.,"juta":1e6,"miliar":1e9,"milyar":1e9,"triliun":1e12}
QUALIFIERS={"wakil","mantan","eks","istri","suami","anak","putra","putri",
            "kakak","adik","calon","tersangka","korban"}


def quantities(words):
    found=[]
    for i,word in enumerate(words):
        clean=re.sub(r"^rp", "", word)
        if clean.isdigit():
            value=float(clean)
        elif word in SMALL:
            value=float(SMALL[word])
        else:
            continue
        end=i+1
        # Dataset punctuation removal splits Indonesian thousands into tokens.
        if clean.isdigit():
            while end<len(words) and words[end].isdigit() and len(words[end])==3 and end-i<3:
                value=value*1000+int(words[end]); end+=1
            if (end+1<len(words) and words[end].isdigit() and len(words[end])<=2
                    and words[end+1] in SCALE):
                value+=int(words[end])/(10**len(words[end])); end+=1
        elif end<len(words) and words[end] in ("puluh","belas","ratus"):
            if words[end]=="belas": value+=10
            else: value*=10 if words[end]=="puluh" else 100
            end+=1
            if end<len(words) and words[end] in SMALL and SMALL[words[end]]<10:
                value+=SMALL[words[end]]; end+=1
        if end<len(words) and words[end] in SCALE:
            value*=SCALE[words[end]]; end+=1
        unit=words[end] if end<len(words) else ""
        if unit in STOP: unit=""
        found.append((i,end,value,unit))
    return found


def linguistic_row(title, content, idf, default):
    tw=tokens(title); cw=tokens(content)
    index=defaultdict(list)
    for j,w in enumerate(cw):
        for stem in forms(w): index[stem].append(j)
    key=[i for i,w in enumerate(tw) if w not in STOP and len(w)>1]
    supports={i:sorted({j for stem in forms(tw[i]) for j in index.get(stem,[])}) for i in key}
    feat={}
    literal=set(cw)
    feat["lg_morph_missing"]=float(sum(not supports[i] for i in key))
    feat["lg_morph_rescued"]=float(sum(bool(supports[i]) and tw[i] not in literal for i in key))
    feat["lg_title_repeated_key"]=float(len([tw[i] for i in key])-len(set(tw[i] for i in key)))
    polarity_gap=[]; polarity_max=[]; qualifier_gap=[]; context_strength=[]
    idfs=np.array([idf.get(tw[i],default) for i in key])
    for i in key:
        if tw[i] in NEGATORS: continue
        positions=supports[i]
        tneg=any(w in NEGATORS for w in tw[max(0,i-3):i])
        tq={w for w in tw[max(0,i-2):i] if w in QUALIFIERS}
        scored=[]
        for j in positions[:60]:
            local=[]
            for k in key:
                if k==i: continue
                valid=[q for q in supports[k] if (q-j)*(k-i)>0 and abs(q-j)<=24]
                if valid:
                    local.append(idf.get(tw[k],default)/(1+.03*min(abs(q-j) for q in valid)))
            score=sum(local)/max(float(idfs.sum()-idf.get(tw[i],default)),1.)
            cneg=any(w in NEGATORS for w in cw[max(0,j-3):j])
            cq={w for w in cw[max(0,j-2):j] if w in QUALIFIERS}
            scored.append((score,float(tneg!=cneg),float(bool(cq-tq))))
        if scored:
            scored.sort(reverse=True)
            best=scored[0]
            context_strength.append(best[0])
            polarity_gap.append(best[0]*best[1])
            polarity_max.append(max(s[0]*s[1] for s in scored))
            qualifier_gap.append(best[0]*best[2])
    _pool(polarity_gap,"lg_polarity_gap",feat)
    _pool(polarity_max,"lg_polarity_any",feat)
    _pool(qualifier_gap,"lg_qualifier_gap",feat)
    _pool(context_strength,"lg_morph_context",feat)
    feat["lg_missing_negative_word"]=float(sum(w in NEGATORS and w not in set(tw) for w in cw[:80]))
    # Ground numerical values jointly with units and nearby headline anchors.
    tq,cq=quantities(tw),quantities(cw)
    numeric_miss=[]; unit_miss=[]; number_gap=[]; number_ratio=[]
    for ti,te,tv,tu in tq:
        context=set(tw[max(0,ti-3):min(len(tw),te+4)])-STOP-set(SCALE)
        candidates=[]
        for ci,ce,cv,cu in cq:
            ccontext=set(cw[max(0,ci-5):min(len(cw),ce+6)])
            overlap=sum(idf.get(w,default) for w in context&ccontext)/max(sum(idf.get(w,default) for w in context),1.)
            same=bool(np.isclose(tv,cv,rtol=.005,atol=.01))
            sameunit=(not tu) or tu==cu
            candidates.append((overlap,same,sameunit,cv))
        numeric_miss.append(float(not any(c[1] for c in candidates)))
        unit_miss.append(float(not any(c[1] and c[2] for c in candidates)))
        if candidates:
            best=max(candidates,key=lambda x:x[0])
            good=max((c[0] for c in candidates if c[1] and c[2]),default=0.)
            number_gap.append(best[0]-good)
            number_ratio.append(abs(np.log((tv+1)/(best[3]+1))))
    feat["lg_quantity_count"]=float(len(tq))
    feat["lg_quantity_missing"]=float(sum(numeric_miss))
    feat["lg_quantity_unit_missing"]=float(sum(unit_miss))
    _pool(number_gap,"lg_quantity_gap",feat)
    _pool(number_ratio,"lg_quantity_logratio",feat)
    # Character case at token level captures regularity without assigning any
    # label directly from formatting.
    raw_words=str(title).split()
    lower=[w[:1].islower() for w in raw_words]
    feat["lg_title_case_changes"]=float(sum(a!=b for a,b in zip(lower,lower[1:])))
    feat["lg_lowercase_nonstop"]=float(sum(w[:1].islower() and w.lower() not in STOP for w in raw_words))
    return feat


def linguistic_features(titles,contents,idf,default,verbose=False):
    rows=[]
    for i,(t,c) in enumerate(zip(titles,contents)):
        rows.append(linguistic_row(t,c,idf,default))
        if verbose and (i+1)%3000==0: print("linguistic features",i+1,flush=True)
    return pd.DataFrame(rows).astype(np.float32)
