# Day 13 — Pretraining, transfer learning and the evidence for it

An encoder is pretrained on a **source task** (a different market's plan downgrade), then transferred to the **target task** (customer churn) with only **160 labelled rows**. Eight arms are compared on one fixed split with one shared evaluation protocol.

**Headline claim.** self_supervised beat frozen_random on test ROC-AUC by +0.083 (95% CI [+0.032, +0.126], 5/5 seeds; diagnostic contrast). Against from-scratch training at 160 labels the best status was **inconclusive**: self_supervised +0.011 AUC (95% CI [-0.002, +0.020], 3/5 seeds).

## What was compared

All arms use the same 14-feature input pipeline, the same `24 → 12 → 1` network, the same batch size (32), optimiser (Adam), L2 (0.001), early-stopping rule (patience 20) and the same validation-tuned threshold.

| arm | role | initialisation | trainable | lr | labels | scaler fitted on |
|---|---|---|---|---|---|---|
| `scratch` | primary | scratch | all layers | 0.005 | 160 | source rows |
| `feature_extract` | primary | supervised | head only | 0.005 | 160 | source rows |
| `fine_tune` | primary | supervised | all layers | 0.001 | 160 | source rows |
| `self_supervised` | primary | self_supervised | head only | 0.005 | 160 | source rows |
| `frozen_random` | control | scratch | head only | 0.005 | 160 | source rows |
| `scratch_own_prep` | control | scratch | all layers | 0.005 | 160 | target train rows |
| `fine_tune_lr` | sensitivity | supervised | all layers | 0.005 | 160 | source rows |
| `scratch_full` | reference | scratch | all layers | 0.005 | all 960 | source rows |

## Results (mean ± std over seeds)

| arm | seeds | trainable params | val AUC | test AUC | test F1 | test log loss | seconds/run |
|---|---|---|---|---|---|---|---|
| `scratch` | 5 | 673 | 0.787 ± 0.009 | 0.781 ± 0.015 | 0.598 ± 0.019 | 0.509 ± 0.014 | 0.09 |
| `feature_extract` | 5 | 13 | 0.805 ± 0.012 | 0.783 ± 0.010 | 0.560 ± 0.046 | 0.501 ± 0.005 | 0.20 |
| `fine_tune` | 5 | 673 | 0.801 ± 0.017 | 0.779 ± 0.006 | 0.590 ± 0.025 | 0.509 ± 0.005 | 0.16 |
| `self_supervised` | 5 | 13 | 0.808 ± 0.015 | 0.792 ± 0.010 | 0.606 ± 0.036 | 0.494 ± 0.008 | 0.47 |
| `frozen_random` | 5 | 13 | 0.702 ± 0.045 | 0.709 ± 0.058 | 0.538 ± 0.067 | 0.556 ± 0.034 | 0.31 |
| `scratch_own_prep` | 5 | 673 | 0.788 ± 0.014 | 0.776 ± 0.014 | 0.584 ± 0.024 | 0.508 ± 0.014 | 0.10 |
| `fine_tune_lr` | 5 | 673 | 0.804 ± 0.015 | 0.782 ± 0.004 | 0.603 ± 0.026 | 0.506 ± 0.004 | 0.12 |
| `scratch_full` | 5 | 673 | 0.816 ± 0.002 | 0.797 ± 0.003 | 0.564 ± 0.071 | 0.488 ± 0.003 | 0.30 |

Charts: `results/curves/<arm>_loss.svg`, `<arm>_auc.svg`, `test_auc.svg`, `trainable_parameters.svg`, `learning_curve.svg`, `domain_shift.svg`, `pretrain_supervised_loss.svg`, `pretrain_self_supervised_mse.svg`.

## Paired comparisons and the claim gate

Each row is a paired comparison on the same seed (same labelled rows, same split), so split noise cancels. The status column is produced by `src/governance.py` under the pre-registered rules, not by judgement.

| contrast | treatment | control | Δ test AUC | 95% CI | wins/losses | sign-test p | status |
|---|---|---|---|---|---|---|---|
| pre_registered | `feature_extract` | `scratch` | +0.002 | [-0.010, +0.012] | 2/3 | 1.000 | **inconclusive** — 95% CI [-0.010, +0.012] includes zero, so the difference is within seed-to-seed noise |
| pre_registered | `fine_tune` | `scratch` | -0.002 | [-0.011, +0.009] | 2/3 | 1.000 | **inconclusive** — 95% CI [-0.011, +0.009] includes zero, so the difference is within seed-to-seed noise |
| pre_registered | `self_supervised` | `scratch` | +0.011 | [-0.002, +0.020] | 3/2 | 1.000 | **inconclusive** — 95% CI [-0.002, +0.020] includes zero, so the difference is within seed-to-seed noise |
| pre_registered | `frozen_random` | `scratch` | -0.072 | [-0.121, -0.037] | 0/5 | 0.062 | **worse** — 95% CI [-0.121, -0.037] lies below zero |
| pre_registered | `scratch_own_prep` | `scratch` | -0.005 | [-0.021, +0.007] | 2/3 | 1.000 | **inconclusive** — 95% CI [-0.021, +0.007] includes zero, so the difference is within seed-to-seed noise |
| pre_registered | `fine_tune_lr` | `fine_tune` | +0.003 | [-0.002, +0.006] | 4/1 | 0.375 | **inconclusive** — 95% CI [-0.002, +0.006] includes zero, so the difference is within seed-to-seed noise |
| diagnostic | `feature_extract` | `frozen_random` | +0.074 | [+0.022, +0.119] | 5/0 | 0.062 | **supported** — 95% CI [+0.022, +0.119] excludes zero, 5/5 seeds agree, and +0.074 clears the 0.020 effect size |
| diagnostic | `self_supervised` | `frozen_random` | +0.083 | [+0.032, +0.126] | 5/0 | 0.062 | **supported** — 95% CI [+0.032, +0.126] excludes zero, 5/5 seeds agree, and +0.083 clears the 0.020 effect size |

`pre_registered` pairs are the ones the design was built around; `diagnostic` pairs ask whether the *representation* beats any frozen features at all. Both are gated by the same rule.

The gate needs four things at once: an interval that excludes zero, a consistent sign across seeds, at least five pairs, and a mean gain of at least 0.02 AUC. With five seeds the sign test cannot go below p = 0.0625, so a supported claim here still means *one dataset, one split, five subsets* — not a general law.

## Label efficiency (Task B: data requirements)

| arm | seeds | label budget | mean test AUC |
|---|---|---|---|
| `scratch` | 5 | 40 | 0.718 |
| `scratch` | 5 | 80 | 0.764 |
| `scratch` | 5 | 160 | 0.781 |
| `scratch` | 5 | 320 | 0.792 |
| `scratch` | 5 | 640 | 0.798 |
| `feature_extract` | 5 | 40 | 0.772 |
| `feature_extract` | 5 | 80 | 0.775 |
| `feature_extract` | 5 | 160 | 0.783 |
| `feature_extract` | 5 | 320 | 0.790 |
| `feature_extract` | 5 | 640 | 0.795 |
| `fine_tune` | 5 | 40 | 0.762 |
| `fine_tune` | 5 | 80 | 0.773 |
| `fine_tune` | 5 | 160 | 0.779 |
| `fine_tune` | 5 | 320 | 0.788 |
| `fine_tune` | 5 | 640 | 0.792 |

A steeper slope means labels pay off faster; a flatter line means the arm already had the information it needed. Compare the slope of `scratch` with `feature_extract` to answer *how many labels the pretraining replaced*.

### The same question as a gated contrast

`feature_extract` minus `scratch` at each budget, paired on seed. This is where a pretrained encoder is supposed to earn its keep: when labels are scarce.

| labels | Δ test AUC | 95% CI | wins/losses | sign-test p | status |
|---|---|---|---|---|---|
| 40 | +0.055 | [+0.006, +0.087] | 4/1 | 0.375 | **inconclusive** — interval excludes zero but only 4 of 5 seeds favour the treatment |
| 80 | +0.011 | [-0.002, +0.028] | 3/2 | 1.000 | **inconclusive** — 95% CI [-0.002, +0.028] includes zero, so the difference is within seed-to-seed noise |
| 160 | +0.002 | [-0.010, +0.012] | 2/3 | 1.000 | **inconclusive** — 95% CI [-0.010, +0.012] includes zero, so the difference is within seed-to-seed noise |
| 320 | -0.002 | [-0.008, +0.004] | 2/3 | 1.000 | **inconclusive** — 95% CI [-0.008, +0.004] includes zero, so the difference is within seed-to-seed noise |
| 640 | -0.004 | [-0.009, +0.000] | 1/4 | 0.375 | **inconclusive** — 95% CI [-0.009, +0.000] includes zero, so the difference is within seed-to-seed noise |

## Domain shift between source and target

* Largest standardised mean difference: **1.261** on `avg_monthly_usage_gb` — shift severity **large**.
* 3 of 14 features exceed |SMD| 0.5; mean |SMD| is 0.411.
* Label shift: source `downgraded` rate 0.340, target `churned` rate 0.312 (difference 0.028).
* Domain classifier (source vs target on the shared features): AUC **0.933**, accuracy 0.910 — domains are trivially separable: the frozen encoder is applied well outside its pretraining distribution.

## Pretraining records

| encoder | objective | rows | epochs run / budget | best val loss | holdout metric | value | seconds |
|---|---|---|---|---|---|---|---|
| `day13-encoder-supervised` | supervised binary classification on the source label (downgrade) | 5100 | 14 / 60 | 0.486 | source holdout ROC-AUC | 0.819 | 0.28 |
| `day13-encoder-self_supervised` | denoising autoencoder reconstruction on source features (no labels) | 5100 | 60 / 60 | 0.084 | clean reconstruction MSE (lower is better) | 0.019 | 3.01 |

The supervised row's holdout score is ROC-AUC on held-out source rows; the self-supervised row's is mean squared error on clean held-out source rows (lower is better). They are different units on purpose — the two objectives are not ranked against each other here.

## Provenance and licences

| dataset | role | rows | positive rate | sha256 | licence |
|---|---|---|---|---|---|
| churn.csv | target task (fine-tuning / evaluation) | 1600 | 0.312 | `8980444859cdd1c6` | project-owned synthetic data |
| source_subscribers.csv | source task (pretraining only) | 6000 | 0.340 | `f7a6a43f99b5c7a3` | project-owned synthetic data |

| model | role | params | trained on | seed | code version | licence |
|---|---|---|---|---|---|---|
| `day13-encoder-supervised` | pretrained encoder (supervised) | 673 | source_subscribers.csv | 7 | a484d15 | project-owned weights, trained on synthetic data in this repository |
| `day13-encoder-self_supervised` | pretrained encoder (self_supervised) | 1478 | source_subscribers.csv | 8 | a484d15 | project-owned weights, trained on synthetic data in this repository |
| `day13-target-self_supervised` | fine-tuned target model (headline arm) | 673 | churn.csv | 11 | a484d15 | project-owned weights, trained on synthetic data in this repository |

**Licence review.** No third-party weights were downloaded or used. Every encoder in this repository was trained here on project-owned synthetic data, so the only licences that apply are this repository's own.

| candidate | code licence | verified | weights / data terms | decision |
|---|---|---|---|---|
| torchvision resnet50 (ImageNet weights) | BSD-3-Clause | yes | inherits the ImageNet terms of access | rejected |
| google-bert/bert-base-uncased | Apache-2.0 | yes | Apache-2.0 (model card) | rejected |
| TabPFN (tabular foundation model) | see repository | no | NOT VERIFIED — check the model card before use | rejected |

*A pretrained model has at least three separate licences to check: the code, the weights, and the terms attached to the data the weights were trained on. Passing the first two does not settle the third.*

## Reproducibility

* Same seed, two runs of `feature_extract`: identical history (53 epochs) = **True**, identical parameters = **True** (`a40c4ec83fb8dac4`).
* A different seed changes the parameters = **True** (`9ccef5836db75735`).
* Environment: Python 3.12.10, NumPy 2.3.5, Windows-11-10.0.26300-SP0, commit `a484d15`.
* Runtime: 33.7 s for the whole experiment (pretraining + 40 arm runs + 75 label-budget runs + diagnostics).

## Caveats stated up front

* **Synthetic data on both sides.** The source and target generators share drivers by construction, so this measures *whether the workflow transfers*, not whether real customer behaviour transfers.
* **Five seeds, one split.** Validation and test are 320 rows each; a 0.02 AUC difference is at the edge of what this design can resolve.
* **The shared scaler is fitted on source rows.** Every arm sees the same inputs, which keeps the comparison fair; `scratch_own_prep` measures what that choice costs the baseline.
* **Fine-tuning uses lr/5.** Applying the from-scratch step size to pretrained weights is a different experiment; `fine_tune_lr` reports it rather than hiding it.
* **`scratch_full` is a ceiling, not a fair pair.** It uses 960 labelled rows against the others' 160.
* **Threshold transfer.** F1 uses a threshold tuned on validation; AUC is the safer comparison and is what the claim gate uses.

## Acceptance criteria → evidence

| criterion | evidence |
|---|---|
| Pretraining, fine-tuning and inference are distinguished | `src/pretraining.py` (source objective) vs `src/transfer.py` (target training) vs `MLP.forward(training=False)`; `pretraining.json` and `strategies.json` record which stage produced which weights |
| Model/data provenance is recorded | `results/provenance.json` (hashes, generator seeds, licences, limitations) and `PROVENANCE.md` |
| Comparison is fair and caveats are stated | one split, one preprocessor, one budget, one threshold rule; `scratch_own_prep`, `frozen_random` and `fine_tune_lr` controls; caveats section above |
| No unsupported performance claim is made | `results/claims.json` + `governance.claim_status`; the headline sentence is generated by `governance.headline_claim` |
| The model pipeline is reproducible | `results/reproducibility.json`, fixed seeds, bit-identical reruns, `tests/test_reproducibility.py` |

