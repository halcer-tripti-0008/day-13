"""Model governance: provenance, licences, and a gate on performance claims.

Three jobs, all of them checkable by a test rather than by good intentions:

1. **Provenance.** Every dataset and every model this project produces gets a
   record with the fields a reviewer needs: where it came from, its hash, how it
   was built, under what licence, and what it must not be used for.
2. **Third-party review.** A registry of pretrained models that *could* have
   been used, with the licence questions that must be answered before adopting
   any of them.  Nothing in that registry was downloaded or used here.
3. **Claim gate.** :func:`claim_status` decides whether a measured difference may
   be described as an improvement.  The rules are pre-registered in
   :mod:`src.config` and applied by code, so the report cannot drift from the
   evidence.

The claim gate is the answer to "no unsupported performance claim is made": a
difference is only *supported* when the paired bootstrap interval excludes zero,
every seed agrees on the sign, at least five pairs exist, and the mean gain
clears the pre-registered 0.02 AUC effect size.  Anything weaker is reported
with the weaker label it earned.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config

# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------
REQUIRED_DATA_FIELDS = (
    "name",
    "role",
    "path",
    "sha256",
    "rows",
    "positive_rate",
    "origin",
    "generator",
    "generator_seed",
    "licence",
    "licence_terms",
    "collected_utc",
    "known_issues",
)

REQUIRED_MODEL_FIELDS = (
    "model_id",
    "version",
    "role",
    "objective",
    "architecture",
    "parameters",
    "encoder_parameters",
    "training_data",
    "training_rows",
    "code_version",
    "seed",
    "created_utc",
    "licence",
    "intended_use",
    "limitations",
    "hyperparameters",
    "evaluation",
)


# ---------------------------------------------------------------------------
# Third-party pretrained models that were considered and rejected
# ---------------------------------------------------------------------------
#: ``verified`` means "checked against the source on 2026-12-22".  Entries that
#: are not verified are recorded as open questions on purpose: a licence field
#: copied from memory is worse than no field at all.
CANDIDATE_PRETRAINED_MODELS: List[Dict[str, object]] = [
    {
        "name": "torchvision resnet50 (ImageNet weights)",
        "task": "image classification",
        "code_licence": "BSD-3-Clause",
        "code_licence_verified": True,
        "code_licence_source": "https://github.com/pytorch/vision/blob/main/LICENSE",
        "weights_licence": "inherits the ImageNet terms of access",
        "training_data_terms": (
            "ImageNet is distributed for non-commercial research; the terms of "
            "access must be read before any commercial use of weights trained on it"
        ),
        "commercial_use": "unclear without reading the ImageNet terms",
        "decision": "rejected",
        "reason": (
            "no image data in this task, no GPU, and the weights' training-data "
            "terms would need a legal read before use"
        ),
    },
    {
        "name": "google-bert/bert-base-uncased",
        "task": "masked language modelling",
        "code_licence": "Apache-2.0",
        "code_licence_verified": True,
        "code_licence_source": "https://huggingface.co/google-bert/bert-base-uncased",
        "weights_licence": "Apache-2.0 (model card)",
        "training_data_terms": "BookCorpus + English Wikipedia",
        "commercial_use": "permitted by Apache-2.0, subject to its notices",
        "decision": "rejected",
        "reason": "tabular task with 14 numeric/categorical columns; no text to encode",
    },
    {
        "name": "TabPFN (tabular foundation model)",
        "task": "small-table classification",
        "code_licence": "see repository",
        "code_licence_verified": False,
        "code_licence_source": "https://github.com/PriorLabs/TabPFN",
        "weights_licence": "NOT VERIFIED — check the model card before use",
        "training_data_terms": "NOT VERIFIED",
        "commercial_use": "NOT VERIFIED",
        "decision": "rejected",
        "reason": (
            "the closest fit to this task, but its weights licence and commercial "
            "terms were not verified offline, and the exercise needs the "
            "pretraining step to be visible rather than packaged"
        ),
    },
]

#: The rule the registry exists to enforce.
LICENCE_RULE = (
    "A pretrained model has at least three separate licences to check: the code, "
    "the weights, and the terms attached to the data the weights were trained on. "
    "Passing the first two does not settle the third."
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git_commit(root: Optional[Path] = None) -> str:
    """Current commit, suffixed ``-dirty`` when the tree has uncommitted changes.

    A version string that silently claims to describe code it does not describe
    is worse than no version string, so the dirty flag is part of the record.
    """
    root = Path(root or config.ROOT)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        return f"{commit}-dirty" if status else commit
    except Exception:
        return "uncommitted"


def environment_record() -> Dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": git_commit(),
        "generated_utc": utc_now(),
        "compute": "CPU only; no GPU, no PyTorch, no scikit-learn, no pandas",
    }


def assert_complete(record: Dict[str, object], required: Sequence[str], label: str) -> None:
    """Raise if a provenance record is missing a field or has an empty one."""
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(f"{label} record is missing fields: {missing}")
    empty = [
        field
        for field in required
        if record[field] in (None, "", [], {})
    ]
    if empty:
        raise ValueError(f"{label} record has empty fields: {empty}")


# ---------------------------------------------------------------------------
# Dataset provenance
# ---------------------------------------------------------------------------
def data_provenance(prepared) -> List[Dict[str, object]]:
    """One record per dataset, including the labels and the licence."""
    records = [
        {
            "name": "churn.csv",
            "role": "target task (fine-tuning / evaluation)",
            "path": str(config.TARGET_DATA_PATH.relative_to(config.ROOT)).replace("\\", "/"),
            "sha256": prepared.fingerprints["target"],
            "rows": len(prepared.target_rows),
            "positive_rate": float(np.mean(prepared.target_labels)),
            "origin": "synthetic generator in src/data.py: generate_target_dataset",
            "generator": "linear-in-log-odds latent model over 7 numeric + 2 categorical drivers",
            "generator_seed": config.DATASET_SEED,
            "licence": "project-owned synthetic data",
            "licence_terms": "no third-party terms; contains no real customer records",
            "collected_utc": "2026-12-22",
            "known_issues": (
                "post-outcome columns churn_reason_code and retention_offer are present "
                "in the CSV and must never be used as features"
            ),
        },
        {
            "name": "source_subscribers.csv",
            "role": "source task (pretraining only)",
            "path": str(config.SOURCE_DATA_PATH.relative_to(config.ROOT)).replace("\\", "/"),
            "sha256": prepared.fingerprints["source"],
            "rows": len(prepared.source_rows),
            "positive_rate": float(np.mean(prepared.source_labels)),
            "origin": "synthetic generator in src/data.py: generate_source_dataset",
            "generator": (
                "same drivers as the target task, different weights, different base "
                "rate and shifted marginals (a different market)"
            ),
            "generator_seed": config.SOURCE_DATASET_SEED,
            "licence": "project-owned synthetic data",
            "licence_terms": "no third-party terms; contains no real customer records",
            "collected_utc": "2026-12-22",
            "known_issues": (
                "label is 'downgraded', not 'churned': the pretrained output layer is "
                "not transferable, only the encoder is"
            ),
        },
    ]
    for record in records:
        assert_complete(record, REQUIRED_DATA_FIELDS, f"dataset {record['name']}")
    return records


# ---------------------------------------------------------------------------
# Model provenance
# ---------------------------------------------------------------------------
def model_provenance(
    pretrained: Dict[str, object],
    prepared,
    environment: Dict[str, object],
    target_arm: Optional[Dict[str, object]] = None,
) -> List[Dict[str, object]]:
    """A record for each pretrained encoder, plus the selected target model."""
    records: List[Dict[str, object]] = []
    for key, result in pretrained.items():
        payload = result.to_dict()
        records.append(
            {
                "model_id": f"day13-encoder-{key}",
                "version": "1.0.0",
                "role": f"pretrained encoder ({key})",
                "objective": payload["objective"],
                "architecture": payload["architecture"],
                "parameters": payload["parameters"],
                "encoder_parameters": payload["encoder_parameters"],
                "training_data": "source_subscribers.csv",
                "training_rows": payload["config"]["fit_rows"],
                "code_version": environment["git_commit"],
                "seed": payload["config"]["seed"],
                "created_utc": environment["generated_utc"],
                "licence": "project-owned weights, trained on synthetic data in this repository",
                "intended_use": (
                    "encoder for transfer to the churn task in this exercise; "
                    "not a general-purpose representation"
                ),
                "limitations": (
                    "trained on synthetic source data with the same feature schema as the "
                    "target; says nothing about transfer between real domains"
                ),
                "hyperparameters": payload["config"],
                "evaluation": payload["extra"],
                "best_validation_loss": float(payload["best_validation_loss"]),
                "epochs_run": int(payload["epochs_run"]),
                "best_epoch": int(payload["best_epoch"]),
                "seconds": round(float(payload["seconds"]), 3),
            }
        )

    if target_arm is not None:
        records.append(
            {
                "model_id": f"day13-target-{target_arm['name']}",
                "version": "1.0.0",
                "role": "fine-tuned target model (headline arm)",
                "objective": "binary classification of churn",
                "architecture": [prepared.n_features] + list(config.ENCODER_HIDDEN) + [1],
                "parameters": int(target_arm["total_parameters"]),
                "encoder_parameters": int(target_arm["encoder_parameters"]),
                "training_data": "churn.csv",
                "training_rows": int(target_arm["n_train"]),
                "code_version": environment["git_commit"],
                "seed": int(target_arm["seed"]),
                "created_utc": environment["generated_utc"],
                "licence": "project-owned weights, trained on synthetic data in this repository",
                "intended_use": "demonstration of a transfer-learning workflow",
                "limitations": (
                    "single synthetic dataset; test AUC is one split of 320 rows and "
                    "must not be read as an expected production performance"
                ),
                "hyperparameters": {
                    "learning_rate": target_arm["strategy"]["learning_rate"],
                    "batch_size": config.BATCH_SIZE,
                    "epochs": config.EPOCHS,
                    "l2": config.L2_PENALTY,
                    "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
                    "threshold": target_arm["threshold"],
                },
                "evaluation": {
                    "validation_roc_auc": target_arm["metrics"]["validation"]["roc_auc"],
                    "test_roc_auc": target_arm["metrics"]["test"]["roc_auc"],
                    "test_f1": target_arm["metrics"]["test"]["f1"],
                },
                "seconds": round(float(target_arm["training"]["seconds"]), 3),
            }
        )

    for record in records:
        assert_complete(record, REQUIRED_MODEL_FIELDS, f"model {record['model_id']}")
    return records


# ---------------------------------------------------------------------------
# Licence review
# ---------------------------------------------------------------------------
def licence_review() -> Dict[str, object]:
    """Summary of the third-party review, derived from the registry."""
    verified = [item for item in CANDIDATE_PRETRAINED_MODELS if item["code_licence_verified"]]
    unverified = [item for item in CANDIDATE_PRETRAINED_MODELS if not item["code_licence_verified"]]
    return {
        "rule": LICENCE_RULE,
        "reviewed_utc": "2026-12-22",
        "candidates": CANDIDATE_PRETRAINED_MODELS,
        "n_candidates": len(CANDIDATE_PRETRAINED_MODELS),
        "n_code_licence_verified": len(verified),
        "n_unverified": len(unverified),
        "third_party_weights_used": False,
        "statement": (
            "No third-party weights were downloaded or used. Every encoder in this "
            "repository was trained here on project-owned synthetic data, so the "
            "only licences that apply are this repository's own."
        ),
    }


# ---------------------------------------------------------------------------
# Claim gate
# ---------------------------------------------------------------------------
def claim_status(
    comparison: Dict[str, object],
    min_effect: float = config.MIN_CLAIM_EFFECT,
    min_pairs: int = config.MIN_CLAIM_SEEDS,
) -> Dict[str, str]:
    """Decide what a measured difference is allowed to be called.

    The checks run in a fixed order so the *weakest* failing condition names the
    status; that way a result never gets a stronger label than its evidence.
    """
    n_pairs = int(comparison["n_pairs"])  # type: ignore[arg-type]
    ci_low = float(comparison["ci_low"])  # type: ignore[arg-type]
    ci_high = float(comparison["ci_high"])  # type: ignore[arg-type]
    delta = float(comparison["mean_difference"])  # type: ignore[arg-type]
    consistent = bool(comparison["consistent_direction"])  # type: ignore[arg-type]

    if n_pairs < min_pairs:
        return {
            "status": "insufficient_seeds",
            "reason": f"only {n_pairs} paired seeds; {min_pairs} are required",
        }
    if ci_high < 0.0:
        return {
            "status": "worse",
            "reason": f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}] lies below zero",
        }
    if ci_low <= 0.0:
        return {
            "status": "inconclusive",
            "reason": (
                f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}] includes zero, so the "
                "difference is within seed-to-seed noise"
            ),
        }
    if not consistent:
        return {
            "status": "inconclusive",
            "reason": (
                f"interval excludes zero but only {comparison['wins']} of "
                f"{n_pairs} seeds favour the treatment"
            ),
        }
    if delta < min_effect:
        return {
            "status": "directional",
            "reason": (
                f"mean difference {delta:+.3f} is below the pre-registered "
                f"{min_effect:.3f} effect size"
            ),
        }
    return {
        "status": "supported",
        "reason": (
            f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}] excludes zero, "
            f"{comparison['wins']}/{n_pairs} seeds agree, and {delta:+.3f} clears "
            f"the {min_effect:.3f} effect size"
        ),
    }


def audit_claims(
    comparisons: Sequence[Dict[str, object]],
    min_effect: float = config.MIN_CLAIM_EFFECT,
    min_pairs: int = config.MIN_CLAIM_SEEDS,
) -> List[Dict[str, object]]:
    """Attach a status to every comparison, for the report and for the tests."""
    rows: List[Dict[str, object]] = []
    for comparison in comparisons:
        verdict = claim_status(comparison, min_effect=min_effect, min_pairs=min_pairs)
        rows.append(
            {
                "treatment": comparison["treatment"],
                "control": comparison["control"],
                "metric": comparison["metric"],
                "treatment_mean": comparison["treatment_mean"],
                "control_mean": comparison["control_mean"],
                "mean_difference": comparison["mean_difference"],
                "ci_low": comparison["ci_low"],
                "ci_high": comparison["ci_high"],
                "wins": comparison["wins"],
                "losses": comparison["losses"],
                "n_pairs": comparison["n_pairs"],
                "sign_test_p": comparison["sign_test_p"],
                "role": comparison.get("treatment_role", ""),
                "contrast": comparison.get("contrast", "pre_registered"),
                **(
                    {"label_budget": comparison["label_budget"]}
                    if "label_budget" in comparison
                    else {}
                ),
                **verdict,
            }
        )
    return rows


def headline_claim(claims: Sequence[Dict[str, object]]) -> str:
    """The sentence the README is allowed to lead with, derived from the claims.

    Two parts, because the honest answer has two parts: what the strongest
    supported contrast was, and what happened in the comparison the exercise was
    actually designed around (transfer arm vs from-scratch at the fixed label
    budget).  If nothing cleared the gate, the sentence says so explicitly — a
    report with no supported claim is a valid outcome and must not be written as
    if it had one.
    """
    supported = [claim for claim in claims if claim["status"] == "supported"]
    pre_registered = [
        claim for claim in supported if claim.get("contrast") == "pre_registered"
    ]
    pool = pre_registered or supported
    if pool:
        best = max(pool, key=lambda claim: float(claim["mean_difference"]))
        first = (
            f"{best['treatment']} beat {best['control']} on test ROC-AUC by "
            f"{float(best['mean_difference']):+.3f} "
            f"(95% CI [{float(best['ci_low']):+.3f}, {float(best['ci_high']):+.3f}], "
            f"{best['wins']}/{best['n_pairs']} seeds; {best['contrast']} contrast)."
        )
    else:
        first = (
            "No comparison in this exercise cleared the pre-registered bar for an "
            "improvement, so no performance gain is claimed."
        )

    baseline_claims = [
        claim
        for claim in claims
        if claim.get("contrast") == "pre_registered"
        and claim["control"] == "scratch"
        and claim["treatment"] != "frozen_random"
        and claim["treatment"] != "scratch_own_prep"
    ]
    if not baseline_claims:
        return first
    order = {
        "supported": 0,
        "directional": 1,
        "inconclusive": 2,
        "insufficient_seeds": 3,
        "worse": 4,
    }
    best_baseline = min(
        baseline_claims,
        key=lambda claim: (order.get(str(claim["status"]), 9), -float(claim["mean_difference"])),
    )
    second = (
        f"Against from-scratch training at {config.TARGET_LABEL_BUDGET} labels the best "
        f"status was **{best_baseline['status']}**: {best_baseline['treatment']} "
        f"{float(best_baseline['mean_difference']):+.3f} AUC "
        f"(95% CI [{float(best_baseline['ci_low']):+.3f}, "
        f"{float(best_baseline['ci_high']):+.3f}], "
        f"{best_baseline['wins']}/{best_baseline['n_pairs']} seeds)."
    )
    return f"{first} {second}"


def unsupported_language(text: str) -> List[str]:
    """Phrases that assert a gain; the report must only use them with evidence."""
    phrases = [
        "significantly better",
        "significant improvement",
        "proves that",
        "state of the art",
        "outperforms",
    ]
    lowered = text.lower()
    return [phrase for phrase in phrases if phrase in lowered]
