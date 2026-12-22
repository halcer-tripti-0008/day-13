# Day 13 — Daily report

**Topics learned:** pretraining objectives and learned representations; feature extraction
vs fine-tuning; frozen layers; domain shift; model/data provenance and licensing;
how to decide whether a measured difference is an improvement.

**What I can explain without notes:** why the pretrained output layer is thrown
away but the encoder is kept; what "frozen" has to mean (bit-for-bit, enforced in
the optimiser and asserted in tests); why a frozen *random* encoder is the control
that makes a transfer result meaningful; how a paired bootstrap interval and a
sign test together decide whether a gain is real; and the three licences attached
to any pretrained model.

**Implementation completed:** eight arms on one fixed split (scratch, feature
extraction, fine-tuning, self-supervised extraction, frozen-random control,
own-preprocessor control, learning-rate sensitivity, full-data reference), two
pretraining objectives (supervised source classification and a denoising
autoencoder), a five-level label-efficiency sweep, a measured domain shift
including a domain classifier, per-dataset and per-model provenance records, a
licence review, and a machine-enforced claim gate. 30 s runtime, 70 tests.

**Tests / experiment results:** `python -m pytest` → see
`results/pytest_output.txt` (all green). `python run_transfer.py` → 40 arm runs
plus 75 label-budget runs. Headline numbers: the pretrained representation beats
frozen random features by **+0.074 AUC [0.022, 0.119], 5/5 seeds** (supported);
against training from scratch at 160 labels the best status is **inconclusive**
(`self_supervised` +0.011 [−0.002, 0.020], 3/5 seeds); at 40 labels feature
extraction leads scratch by **+0.055 [0.006, 0.087]** but with 4/5 seeds, so the
gate refuses the claim.

---

## One bug or challenge and its root cause

**Symptom.** The first full run had `self_supervised` at **0.573** test AUC —
*below* the frozen-random control (0.615). A representation that is worse than
noise-shaped features is a red flag, not a result.

**What I checked first.** The autoencoder itself: reconstruction MSE 0.019 against
an input variance of 0.687 (R² ≈ 0.97), 74–89% of hidden units active on both
source and target rows. The encoder was healthy. So the problem was in how it was
being *used*.

**Root cause.** The training budget, not the representation. `config.EPOCHS` was
60 — generous for an arm that updates 673 parameters, but binding for a head-only
arm that updates 13. The arm's validation AUC was still climbing when training
stopped (0.722 at epoch 60 and rising), and a linear probe trained from a random
head on 160 rows needs more steps to reach its optimum than an end-to-end network
does. The comparison was therefore confounded: it measured *optimisation steps*,
not *representation quality*. With the same features and a 200-epoch cap the same
encoder reaches 0.792 — the best arm in the matrix.

**Fix.** Raise the cap to 200 epochs with patience 20 and let early stopping, not
the epoch cap, end each run. This is the honest fix rather than a tuning trick:
the budget must be generous enough that *every* arm can converge, otherwise the
arms are not comparable. Re-ran everything; `self_supervised` went from 0.573 to
0.792, `frozen_random` from 0.615 to 0.709, and the ordering became interpretable.

**Second bug, caught in review before it produced a number.** `run_strategy`
drew a labelled subset with `data.label_subset_indices(...)`, which returns row
indices into the CSV, and then used them to index `y_target_train`, which is
ordered by *split position*. Two different index spaces; the labels would have
been silently scrambled for every arm. Root cause: `PreparedData` stores matrices
in split order but the subset helper works in CSV order. Fix: the helper is now
called with positions inside the split (`range(len(splits["train"]))`), and the
comment in `run_strategy` says which index space it is. A scrambled-label run
would still have produced plausible-looking AUCs, which is exactly why it is
worth writing down.

---

## One design decision and why

**A frozen *random* encoder as a control.** The obvious comparison is
"pretrained vs from scratch". It is also the wrong one on its own, because
"feature extraction beat from-scratch training" can mean two very different
things: the pretrained *representation* is better, or simply *freezing* a
non-linear encoder and fitting a linear head on top is a good regulariser for 160
rows. Those have opposite implications for whether pretraining is worth its cost.

So the matrix includes `frozen_random`: the identical architecture, the identical
13-parameter head, the identical budget — with an untrained encoder. The result
is decisive. `feature_extract` 0.783 vs `frozen_random` 0.709: **+0.074
[0.022, 0.119], 5/5 seeds**, supported by the gate. The gain is in the
representation. At the same time `feature_extract` vs `scratch` is +0.002
[−0.010, 0.012]: at 160 labels the representation is not worth more than training
the whole network. Both statements are true, and without the control I could only
have made the second one — which would have been the wrong lesson to take away.

## Blocker and what I tried

PyTorch has no wheel for Windows-ARM64 on Python 3.12 here, and the machine's
application-control policy blocks several compiled extensions (NumPy 2.5.5 will
not load; `pip.exe` itself is blocked, so installs go through `python -m pip`).
Tried: `pip download torch` (no matching distribution), and building the encoder
with PyTorch's `torchvision` pretrained weights (blocked on the same wheel
problem). Resolution: pretrain locally on a source task I own, in NumPy. That
turned the blocker into the day's governance content — since no third-party
weights are used, `licence_review.json` records the three candidates that were
considered, why each was rejected, and the three-licence rule that would have to
be satisfied to adopt any of them.

## Tomorrow's plan

* Repeat the 40-label contrast with ten seeds: it is the one result sitting on the
  edge of the gate (+0.055, 4/5), and the current design cannot settle it.
* Try transductive pretraining: the same denoising autoencoder on unlabelled
  *target* rows, to separate "prior from another domain" from "prior from the
  same features".
* Run one real pretrained model end-to-end (a text task with `bert-base-uncased`,
  Apache-2.0, verified) so the licence review has teeth rather than being a
  table of rejections.
* Add a calibration check (reliability curve) for the headline arm, since the
  probabilities are currently read as rankings only.
