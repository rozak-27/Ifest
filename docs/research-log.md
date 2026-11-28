# Research log

## Objective and deliverable

Reach the top three on the IFEST DAC 2026 public leaderboard with a technically
defensible method. Deliver a self-contained notebook executed from competition
CSV inputs, with reproducible validation, ablations, error analysis, references,
and submission generation. The paper accounts for 70% of the competition score.

## Starting evidence — 2026-09-08

- Kaggle CLI 2.2.4 works in micromamba base.
- Team `ketintangbase`: rank 9, public Macro F1 0.92909.
- Third-place score: 0.95681. First and second: 0.98979 and 0.97449.
- Recent submissions: v3 0.92909, v4 0.92253, v5 0.91790,
  executed notebook 0.92088. Public leaderboard covers 30% of test data.
- Data: 14,397 training rows (1,437 negative) and 3,603 test rows.
- Existing notebook reports nested-threshold Macro F1 0.9278 and 362 errors;
  280 occur among articles without a duplicate. These estimates require a
  validation audit before they can be used as unbiased paper results.
- Existing local script artifacts are incomplete. An existing remote workspace
  is available at `/mnt/home/nafis/ifest`; inspect it before rebuilding caches.
- Local machine: Apple M4, 16 GiB RAM, PyTorch MPS available.
- Remote: two RTX 3060 12 GiB GPUs; both were occupied at initial inspection.

## Confirmed implementation and validation issues

1. Synthetic pair reversal swaps A/B features but does not negate signed
   `d_*_delta` features. A direct recomputation test produced ten discrepancies.
2. The repair scorer is trained globally on synthetic examples whose source
   articles were selected using positive training labels, including outer
   validation positives. It must be fitted inside the validation boundary.
3. Globally precomputed out-of-fold stack/retrieval scores are reused to assess
   downstream models. Their training dependencies must respect each outer
   split, including when ablation split seeds change.
4. Existing text representations use test text during fitting. New confirmatory
   runs should fit representations on the training partition only.
5. Existing deterministic provenance/label propagation needs reconciliation with
   the rule against label reconstruction. Do not produce new submissions by
   manually assigning labels or enforcing assumed class quotas.
6. The notebook's “semantic only” ablation still includes structural features;
   a genuinely independent-pair semantic baseline needs separate measurement.

## Experiment policy

- Preserve historical submissions and the original executed notebook.
- Keep test labels and public-score feedback out of training and threshold
  selection. Use the leaderboard to verify selected candidates, not to infer
  individual test labels.
- Use article-grouped outer validation; train any supervised intermediate
  scorer inside that boundary. Inner validation selects thresholds and settings.
- Record exact configurations, data/code hashes, package versions, elapsed
  times, predictions and feature ablations for each substantive run.
- Report both overall Macro F1 and performance on clean articles without a
  duplicate; distinguish independent-pair and batch-comparison methods.
- Use no pretrained language models, LLM-generated labels/embeddings, or AutoML.
- Respect the three-submission daily limit and preserve the current best entry.

## Literature to evaluate

- Parikh et al. (2016), *A Decomposable Attention Model for Natural Language
  Inference*: https://aclanthology.org/D16-1244/
- Bojanowski et al. (2017), *Enriching Word Vectors with Subword Information*:
  https://aclanthology.org/Q17-1010/
- Guo et al., *A Deep Relevance Matching Model for Ad-hoc Retrieval*:
  https://arxiv.org/abs/1711.08611

These are methodological references, not external training data or pretrained
weights. No outcome is claimed for a method until a recorded experiment exists.
