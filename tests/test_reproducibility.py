"""Reproducibility: same seed, same epochs, same bits; different seed, different model."""

from __future__ import annotations

import json
from pathlib import Path

from src import config, transfer

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_same_seed_reproduces_every_epoch_and_parameter(prepared, pretrained):
    payload = transfer.reproducibility_check(
        prepared, pretrained, seed=11, epochs=8, patience=3
    )
    assert payload["same_history"] is True
    assert payload["same_parameters"] is True
    assert payload["same_metrics"] is True
    assert payload["epochs_compared"] >= 1
    assert payload["different_seed_changes_parameters"] is True


def test_committed_reproducibility_record_is_positive():
    payload = json.loads((RESULTS / "reproducibility.json").read_text(encoding="utf-8"))
    assert payload["same_history"] is True
    assert payload["same_parameters"] is True
    assert payload["same_metrics"] is True
    assert payload["different_seed_changes_parameters"] is True
    assert payload["epochs_compared"] > 0


def test_committed_environment_record_matches_the_pinned_numpy():
    import numpy as np

    payload = json.loads((RESULTS / "environment.json").read_text(encoding="utf-8"))
    assert payload["numpy"] == np.__version__
    assert payload["python"].startswith("3.")
    assert payload["generated_utc"]


def test_runs_are_identified_by_seed_so_a_rerun_is_comparable():
    payload = json.loads((RESULTS / "strategies.json").read_text(encoding="utf-8"))
    seeds = payload["seeds"]
    for run in payload["runs"]:
        assert run["seed"] in seeds
        assert len(run["parameters_sha256"]) == 16
        assert run["training"]["epochs_run"] >= 1
