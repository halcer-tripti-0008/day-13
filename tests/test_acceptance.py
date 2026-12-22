"""Acceptance criteria and submission checklist, asserted against the artifacts."""

from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

import pytest

from src import config, governance, transfer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
def test_readme_has_the_required_sections():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in (
        "## Setup",
        "## The design",
        "## Results",
        "## Pretraining vs fine-tuning vs inference",
        "## Provenance and licences",
        "## Reproducibility",
        "## Assumptions",
        "## Limitations",
        "## Technical viva",
    ):
        assert heading in text, f"README is missing {heading!r}"


def test_readme_explains_the_study_topics():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for keyword in (
        "pretraining",
        "fine-tuning",
        "inference",
        "feature extraction",
        "frozen",
        "domain shift",
        "licence",
        "data requirement",
        "reproducib",
    ):
        assert keyword in text, f"README does not explain {keyword!r}"


def test_readme_documents_commands_and_environment():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "python run_transfer.py" in text
    assert "python -m pytest" in text
    assert "pip install -r requirements.txt" in text
    assert "2.3.5" in text


def test_report_has_every_daily_section():
    text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    for section in (
        "Topics learned",
        "What I can explain without notes",
        "Implementation completed",
        "Tests / experiment results",
        "One bug or challenge",
        "One design decision",
        "Blocker",
        "Tomorrow's plan",
    ):
        assert section in text, f"REPORT.md is missing {section!r}"


def test_provenance_document_records_datasets_and_models():
    text = (ROOT / "PROVENANCE.md").read_text(encoding="utf-8")
    for heading in ("## Datasets", "## Models", "## Third-party review", "## Usage constraints"):
        assert heading in text, f"PROVENANCE.md is missing {heading!r}"


# ---------------------------------------------------------------------------
# Artifacts exist and agree with the code
# ---------------------------------------------------------------------------
def test_committed_artifacts_exist():
    required = [
        "summary.md",
        "run_output.txt",
        "strategies.json",
        "strategies.csv",
        "comparisons.json",
        "claims.json",
        "learning_curve.json",
        "learning_curve.csv",
        "domain_shift.json",
        "pretraining.json",
        "provenance.json",
        "licence_review.json",
        "environment.json",
        "reproducibility.json",
        "pytest_output.txt",
        "curves/test_auc.svg",
        "curves/trainable_parameters.svg",
        "curves/learning_curve.svg",
        "curves/domain_shift.svg",
        "curves/pretrain_supervised_loss.svg",
        "curves/pretrain_self_supervised_mse.svg",
        "model/encoder_supervised.npz",
        "model/encoder_self_supervised.npz",
        "model/target_model.npz",
        "model/target_model.json",
    ]
    for name in required:
        assert (RESULTS / name).exists(), f"results/{name} is missing"


def test_every_arm_has_a_history_and_two_curves():
    payload = _json(RESULTS / "strategies.json")
    for run in payload["runs"]:
        history = RESULTS / "history" / f"{run['name']}_seed{run['seed']}.csv"
        assert history.exists(), f"missing history for {run['name']} seed {run['seed']}"
        with history.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == int(run["training"]["epochs_run"])
        for suffix in ("loss", "auc"):
            curve = RESULTS / "curves" / f"{run['name']}_{suffix}.svg"
            assert curve.exists()
            assert curve.read_text(encoding="utf-8").lstrip().startswith("<svg")


def test_committed_matrix_matches_the_code():
    payload = _json(RESULTS / "strategies.json")
    assert payload["seeds"] == config.SEEDS
    assert len(payload["runs"]) == len(transfer.STRATEGIES) * len(config.SEEDS)
    assert {run["name"] for run in payload["runs"]} == {
        spec.name for spec in transfer.STRATEGIES
    }
    for run in payload["runs"]:
        assert run["trainable_parameters"] <= run["total_parameters"]


def test_strategies_csv_is_complete_and_well_formed():
    with (RESULTS / "strategies.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(transfer.STRATEGIES) * len(config.SEEDS)
    for row in rows:
        assert 0.0 <= float(row["test_auc"]) <= 1.0
        assert 0.0 <= float(row["validation_auc"]) <= 1.0
        assert float(row["best_validation_loss"]) > 0.0
        assert int(row["epochs_run"]) >= 1
        if row["frozen_layers"] != "0":
            assert row["frozen_layers_unchanged"] == "True"


# ---------------------------------------------------------------------------
# The claim gate, checked against the committed evidence
# ---------------------------------------------------------------------------
def test_every_committed_claim_obeys_the_gate():
    comparisons = {
        (item["treatment"], item["control"], item["metric"]): item
        for item in _json(RESULTS / "comparisons.json")
    }
    claims = _json(RESULTS / "claims.json")
    assert claims, "no claims were audited"
    for claim in claims:
        key = (claim["treatment"], claim["control"], claim["metric"])
        assert key in comparisons, f"claim {key} has no comparison record"
        expected = governance.claim_status(comparisons[key])
        assert claim["status"] == expected["status"], (
            f"{key} is stored as {claim['status']} but the rule says {expected['status']}"
        )


def test_supported_claims_meet_every_condition():
    for claim in _json(RESULTS / "claims.json"):
        if claim["status"] != "supported":
            continue
        assert claim["ci_low"] > 0.0
        assert claim["wins"] == claim["n_pairs"]
        assert claim["mean_difference"] >= config.MIN_CLAIM_EFFECT
        assert claim["n_pairs"] >= config.MIN_CLAIM_SEEDS


def test_summary_reports_every_claim_and_its_status():
    text = (RESULTS / "summary.md").read_text(encoding="utf-8")
    for claim in _json(RESULTS / "claims.json"):
        assert claim["status"] in text
        assert claim["treatment"] in text
    assert "Headline claim" in text
    assert "Acceptance criteria" in text


def test_readme_headline_matches_the_generated_claim():
    claims = _json(RESULTS / "claims.json")
    expected = governance.headline_claim(claims)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert expected in text, "README must quote the generated headline verbatim"


def test_readme_does_not_use_unearned_language():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert governance.unsupported_language(text) == []


def test_readme_quotes_the_committed_numbers():
    payload = _json(RESULTS / "strategies.json")
    summary = {row["name"]: row for row in payload["arm_summary"]}
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for arm in ("scratch", "feature_extract", "frozen_random", "scratch_full"):
        value = summary[arm]["test_auc"]["mean"]
        assert f"{value:.3f}" in text, f"README does not quote {arm}'s test AUC ({value:.3f})"


# ---------------------------------------------------------------------------
# Governance artifacts
# ---------------------------------------------------------------------------
def test_provenance_record_is_complete_for_every_entry():
    payload = _json(RESULTS / "provenance.json")
    assert len(payload["datasets"]) == 2
    assert len(payload["models"]) >= 3
    for record in payload["datasets"]:
        governance.assert_complete(record, governance.REQUIRED_DATA_FIELDS, "dataset")
    for record in payload["models"]:
        governance.assert_complete(record, governance.REQUIRED_MODEL_FIELDS, "model")


def test_licence_review_is_recorded_and_claims_no_third_party_weights():
    payload = _json(RESULTS / "licence_review.json")
    assert payload["third_party_weights_used"] is False
    assert payload["n_candidates"] >= 3
    for candidate in payload["candidates"]:
        assert candidate["decision"] in {"rejected", "adopted", "deferred"}
        assert candidate["reason"]


def test_domain_shift_record_is_present_and_consistent():
    payload = _json(RESULTS / "domain_shift.json")
    assert payload["features"]
    assert payload["severity"] in {"negligible", "small", "medium", "large"}
    largest = max(payload["features"], key=lambda row: row["abs_smd"])
    assert largest["abs_smd"] == pytest.approx(payload["max_abs_smd"])
    assert 0.0 <= payload["labels"]["source_positive_rate"] <= 1.0


def test_pretraining_record_shows_two_different_objectives():
    payload = _json(RESULTS / "pretraining.json")
    assert len(payload) == 2
    objectives = {record["model_id"]: record["objective"] for record in payload}
    assert any("supervised binary classification" in value for value in objectives.values())
    assert any("no labels" in value for value in objectives.values())
    for record in payload:
        assert record["training_rows"] > 0
        assert record["encoder_parameters"] > 0


# ---------------------------------------------------------------------------
# Submission checklist
# ---------------------------------------------------------------------------
def test_pytest_output_is_saved_and_green():
    text = (RESULTS / "pytest_output.txt").read_text(encoding="utf-8")
    assert "passed" in text
    assert "failed" not in text.lower()
    assert re.search(r"\d+ passed", text)


def test_git_repository_has_a_meaningful_commit():
    if not (ROOT / ".git").exists():
        pytest.fail("day_13 is not a git repository (submission checklist)")
    subject = subprocess.check_output(
        ["git", "log", "-1", "--pretty=%s"], cwd=str(ROOT), text=True
    ).strip()
    assert len(subject) > 15
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT), text=True)
    assert "results/" not in status, "results/ should be committed, not left dirty"
