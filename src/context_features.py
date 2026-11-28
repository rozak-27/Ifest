"""Leave-one-token-out, directional evidence alignment for headline grounding.

The candidate word is excluded when locating its supporting context. This avoids
letting an entity's occurrence elsewhere in the article select its own evidence.
All learned quantities (IDF and the entity vocabulary) are supplied by the caller.
"""
from collections import defaultdict
import re
import unicodedata

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from common import NEGATORS, STOP


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).lower())


def surface_form(word):
    # Clitic stripping only: avoid equating unrelated named entities using
    # aggressive stemming or any external linguistic vocabulary.
    for suffix in ("nya", "lah", "kah", "ku", "mu"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def surface_matches(title_words, content_words):
    """Exact and transparent abbreviation matches with explicit positions."""
    positions = defaultdict(list)
    forms = defaultdict(list)
    for j, word in enumerate(content_words):
        positions[word].append(j)
        forms[surface_form(word)].append(j)
    match = np.zeros((len(title_words), len(content_words)), np.float32)
    for i, word in enumerate(title_words):
        match[i, positions.get(word, [])] = 1.0
        match[i, forms.get(surface_form(word), [])] = np.maximum(
            match[i, forms.get(surface_form(word), [])], .94)
        if len(word) < 4 or len(word) > 10:
            continue
        # Prefix blends: e.g. two characters of 'jawa' + 'barat' -> 'jabar'.
        # Permit intervening function words, with no corpus-wide acronym map.
        for cut in range(2, len(word)-1):
            left, right = word[:cut], word[cut:]
            for j, cw in enumerate(content_words):
                if not cw.startswith(left):
                    continue
                if any(x.startswith(right) for x in content_words[j+1:j+5]):
                    match[i, j] = max(match[i, j], .92)
        if 2 <= len(word) <= 6:
            for j in range(max(0, len(content_words)-len(word)+1)):
                if all(content_words[j+k].startswith(ch) for k, ch in enumerate(word)):
                    match[i, j] = max(match[i, j], .88)
    return match


def _pool(values, name, features, default=0.0):
    v = np.asarray(values, dtype=float)
    if not len(v):
        v = np.asarray([default])
    features[name+"_min"] = float(v.min())
    features[name+"_max"] = float(v.max())
    features[name+"_mean"] = float(v.mean())
    features[name+"_p25"] = float(np.quantile(v, .25))
    features[name+"_top2"] = float(np.sort(v)[-2:].mean())


def contextual_row(title, content, entity, idf, default):
    tw = [w for w in tokens(title) if w not in STOP and len(w)>1]
    cw = tokens(content)
    if not tw:
        tw = ["__empty_title__"]
    if not cw:
        cw = ["__empty_article__"]
    match = surface_matches(tw, cw)
    k, length = match.shape
    weights = np.array([idf.get(w, default) for w in tw], np.float32)
    is_entity = np.array([w in entity for w in tw])
    content_entity = np.array([w in entity and w not in STOP for w in cw])
    content_key = np.array([w not in STOP and len(w)>1 for w in cw])
    feats = {}
    maximum = match.max(1)
    _pool(maximum, "cx_surface", feats)
    feats["cx_surface_missing"] = float(np.sum(maximum<.85))
    feats["cx_ent_surface_missing"] = float(np.sum((maximum<.85)&is_entity))
    for window in (8, 24, 60):
        left = sliding_window_view(np.pad(match, ((0,0),(window,0))), window, axis=1)[:, :length].max(-1)
        right = sliding_window_view(np.pad(match, ((0,0),(0,window))), window, axis=1)[:, 1:length+1].max(-1)
        lc = np.cumsum(left * weights[:,None], axis=0)
        rc = np.cumsum((right * weights[:,None])[::-1], axis=0)[::-1]
        gaps, ratios, coherent, unsupported, neg_gap = [], [], [], [], []
        ent_gaps, ent_ratios, ent_coherent = [], [], []
        for i, word in enumerate(tw):
            score = np.zeros(length, np.float32)
            if i:
                score += lc[i-1]
            if i+1<k:
                score += rc[i+1]
            score /= max(float(weights.sum()-weights[i]), 1.0)
            eligible = content_entity if is_entity[i] and content_entity.any() else content_key
            best = float(score[eligible].max()) if eligible.any() else 0.0
            evidence = match[i] >= .85
            own = float(score[evidence].max()) if evidence.any() else 0.0
            gap = best-own
            ratio = own/max(best, .05)
            gaps.append(gap); ratios.append(ratio); coherent.append(own)
            unsupported.append(best if not evidence.any() else 0.0)
            if is_entity[i]:
                ent_gaps.append(gap); ent_ratios.append(ratio); ent_coherent.append(own)
            if word in NEGATORS:
                neg_gap.append(gap)
        prefix = f"cx_w{window}"
        _pool(gaps, prefix+"_gap", feats)
        _pool(ratios, prefix+"_ratio", feats, 1.0)
        _pool(coherent, prefix+"_evidence", feats)
        _pool(ent_gaps, prefix+"_entity_gap", feats)
        _pool(ent_ratios, prefix+"_entity_ratio", feats, 1.0)
        _pool(ent_coherent, prefix+"_entity_evidence", feats)
        feats[prefix+"_unsupported_context"] = max(unsupported, default=0.)
        feats[prefix+"_negation_gap"] = max(neg_gap, default=0.)
        feats[prefix+"_contradicted"] = float(np.sum(np.asarray(gaps)>.2))
    # Ordered lexical links retain entity/predicate relationships at multiple
    # distances. Coverage alone cannot distinguish an actor from a bystander.
    distances, reversed_links, ent_distances = [], [], []
    for i in range(k-1):
        a = np.flatnonzero(match[i]>=.85)
        b = np.flatnonzero(match[i+1]>=.85)
        if len(a) and len(b):
            delta = b[None,:]-a[:,None]
            ahead = delta[delta>0]
            absolute = np.abs(delta).min()
            dist = min(float(ahead.min()) if len(ahead) else length+1, 1000.)
            reverse = float(not len(ahead) or absolute < dist)
        else:
            dist, reverse = float(min(length+1, 1000)), 0.0
        distances.append(np.log1p(dist)); reversed_links.append(reverse)
        if is_entity[i] or is_entity[i+1]:
            ent_distances.append(np.log1p(dist))
    _pool(distances, "cx_link_distance", feats)
    _pool(ent_distances, "cx_entity_link_distance", feats)
    feats["cx_reverse_links"] = float(np.mean(reversed_links)) if reversed_links else 0.
    # Maximum weighted ordered subsequence, computed without a language model.
    dp = np.zeros(length+1, np.float32)
    for i in range(k):
        candidate = dp[:-1] + weights[i]*match[i]
        dp[1:] = np.maximum.accumulate(np.maximum(dp[1:], candidate))
    feats["cx_ordered_coverage"] = float(dp[-1]/max(weights.sum(),1.))
    feats["cx_order_loss"] = float(np.dot(weights,maximum)/max(weights.sum(),1.) - feats["cx_ordered_coverage"])
    return feats


def contextual_features(titles, contents, entity, idf, default, verbose=False):
    rows = []
    for i, (t, c) in enumerate(zip(titles, contents)):
        rows.append(contextual_row(t,c,entity,idf,default))
        if verbose and (i+1)%3000 == 0:
            print("context features", i+1, flush=True)
    return pd.DataFrame(rows).astype(np.float32)


def group_relative_features(features, groups):
    """Permutation-equivariant summaries of input features, without labels.

    Unlike a quota decoder, this does not presume any title in a group is true,
    or prescribe how many positive/negative labels a group must contain.
    """
    group = features.groupby(np.asarray(groups), sort=False)
    blocks = [features]
    for statistic in ("min", "max", "mean"):
        value = group.transform(statistic)
        blocks.append(value.add_prefix(f"peer_{statistic}_"))
        blocks.append((features-value).add_prefix(f"relative_{statistic}_"))
    result = pd.concat(blocks, axis=1)
    result["peer_count"] = group[features.columns[0]].transform("size").astype(np.float32)
    return result.astype(np.float32)
