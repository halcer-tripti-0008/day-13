"""Governance: provenance completeness, licence review and the claim gate."""

from __future__ import annotations

import numpy as np
import pytest

from src import config, governance


def _comparison(**overrides):
    payload = {
        "treatment": "feature_extract",
        "control": "scratch",
        "metric": "test_roc_auc",
        "treatment_mean": 0.80,
        "control_mean": 0.75,
        "mean_difference": 0.05,
        "ci_low": 0.01,
        "ci_high": 0.09,
        "wins": 5,
        "losses": 0,
        "ties": 0,
        "n_pairs": 5,
        "sign_test_p": 0.0625,
        "consistent_direction": True,
        "contrast": "pre_registered",
    }
    payload.update(overrides)
    return payload


def test_a_clean_win_is_supported():
    verdict = governance.claim_status(_comparison())
    assert verdict["status"] == "supported"
    assert "excludes zero" in verdict["reason"]


def test_interval_that_includes_zero_is_inconclusive():
    verdict = governance.claim_status(_comparison(ci_low=-0.01, ci_high=0.09))
    assert verdict["status"] == "inconclusive"


def test_one_dissenting_seed_blocks_a_claim():
    verdict = governance.claim_status(_comparison(wins=4, losses=1, consistent_direction=False))
    assert verdict["status"] == "inconclusive"
    assert "4 of 5" in verdict["reason"]


def test_small_effect_is_only_directional():
    verdict = governance.claim_status(_comparison(mean_difference=0.01, ci_low=0.002, ci_high=0.02))
    assert verdict["status"] == "directional"


def test_negative_interval_is_worse():
    verdict = governance.claim_status(_comparison(mean_difference=-0.05, ci_low=-0.09, ci_high=-0.01))
    assert verdict["status"] == "worse"


def test_too_few_seeds_is_never_supported():
    verdict = governance.claim_status(_comparison(n_pairs=2, wins=2))
    assert verdict["status"] == "insufficient_seeds"


def test_the_gate_is_stricter_than_a_bare_confidence_interval():
    """A CI that excludes zero is necessary but not sufficient."""
    verdict = governance.claim_status(_comparison(wins=3, losses=2, consistent_direction=False))
    assert verdict["status"] != "supported"


def test_audit_claims_carries_the_contrast_and_budget():
    claims = governance.audit_claims(
        [_comparison(contrast="label_efficiency", label_budget=40)]
    )
    assert claims[0]["contrast"] == "label_efficiency"
    assert claims[0]["label_budget"] == 40
    assert claims[0]["status"] == "supported"


def test_headline_says_so_when_nothing_is_supported():
    claims = governance.audit_claims([_comparison(ci_low=-0.01)])
    headline = governance.headline_claim(claims)
    assert "no performance gain is claimed" in headline.lower()


def test_headline_prefers_a_pre_registered_contrast():
    claims = governance.audit_claims(
        [
            _comparison(contrast="diagnostic", mean_difference=0.20, ci_low=0.1, ci_high=0.3),
            _comparison(contrast="pre_registered", mean_difference=0.05, ci_low=0.01, ci_high=0.09),
        ]
    )
    headline = governance.headline_claim(claims)
    assert "pre_registered" in headline
    assert "+0.050" in headline


def test_data_provenance_is_complete_and_hashes_the_files(prepared):
    records = governance.data_provenance(prepared)
    assert len(records) == 2
    for record in records:
        governance.assert_complete(record, governance.REQUIRED_DATA_FIELDS, "dataset")
        assert len(record["sha256"]) == 16
        assert record["licence"]
    assert {record["name"] for record in records} == {"churn.csv", "source_subscribers.csv"}


def test_model_provenance_covers_both_encoders_and_the_target_model(prepared, pretrained):
    environment = governance.environment_record()
    run = {
        "name": "feature_extract",
        "seed": 11,
        "n_train": 160,
        "total_parameters": 673,
        "encoder_parameters": 649,
        "threshold": 0.4,
        "strategy": {"learning_rate": 0.005},
        "metrics": {
            "validation": {"roc_auc": 0.8},
            "test": {"roc_auc": 0.8, "f1": 0.6},
        },
        "training": {"seconds": 0.2},
    }
    records = governance.model_provenance(pretrained, prepared, environment, target_arm=run)
    assert len(records) == 3
    for record in records:
        governance.assert_complete(record, governance.REQUIRED_MODEL_FIELDS, "model")
        assert record["licence"]
        assert record["limitations"]
        assert record["intended_use"]


def test_assert_complete_rejects_a_missing_field():
    with pytest.raises(ValueError):
        governance.assert_complete({"name": "x"}, ("name", "sha256"), "dataset")


def test_assert_complete_rejects_an_empty_field():
    with pytest.raises(ValueError):
        governance.assert_complete({"name": "x", "sha256": ""}, ("name", "sha256"), "dataset")


def test_licence_review_records_the_questions_and_no_downloads():
    review = governance.licence_review()
    assert review["third_party_weights_used"] is False
    assert review["n_candidates"] == len(governance.CANDIDATE_PRETRAINED_MODELS)
    for candidate in review["candidates"]:
        for field in (
            "name",
            "code_licence",
            "weights_licence",
            "training_data_terms",
            "commercial_use",
            "decision",
            "reason",
        ):
            assert candidate[field], f"{candidate['name']} is missing {field}"
    assert "weights" in review["rule"] and "data" in review["rule"]


def test_environment_record_captures_the_versions():
    environment = governance.environment_record()
    assert environment["python"]
    assert environment["numpy"] == np.__version__
    assert environment["platform"]
    assert environment["generated_utc"]
    assert environment["compute"]


def test_unsupported_language_is_detected():
    assert governance.unsupported_language("this is significantly better than before")
    assert governance.unsupported_language("this is a measured, bounded result") == []


def test_claim_policy_constants_are_pre_registered():
    assert config.MIN_CLAIM_EFFECT > 0
    assert config.MIN_CLAIM_SEEDS >= 5
    assert 0.0 < config.CLAIM_CONFIDENCE < 1.0
