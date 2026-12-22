"""The transfer arms: freezing, label budgets, seeds and the shared protocol."""

from __future__ import annotations

import numpy as np
import pytest

from src import config, transfer


def test_strategy_table_is_internally_consistent():
    names = [spec.name for spec in transfer.STRATEGIES]
    assert len(names) == len(set(names)), "duplicate arm names"
    for spec in transfer.STRATEGIES:
        assert spec.role in {"primary", "control", "sensitivity", "reference"}
        assert spec.initialisation in {"scratch", "supervised", "self_supervised"}
        assert spec.trainable in {"all", "head"}
        assert spec.learning_rate > 0
        assert spec.description
        assert spec.label_budget in {-1, config.TARGET_LABEL_BUDGET}
        if spec.control:
            assert spec.control in transfer.STRATEGY_BY_NAME


def test_only_the_documented_things_change_between_arms():
    """Capacity, batch size, L2 and patience are global constants, not arm knobs."""
    for spec in transfer.STRATEGIES:
        assert config.ENCODER_HIDDEN == [24, 12]
        assert config.BATCH_SIZE == 32
        assert config.L2_PENALTY == 1e-3
    learning_rates = {spec.learning_rate for spec in transfer.STRATEGIES}
    assert learning_rates == {config.LEARNING_RATE, config.FINE_TUNE_LEARNING_RATE}
    preprocessors = {spec.preprocessor for spec in transfer.STRATEGIES}
    assert preprocessors == {"shared", "target_fit"}
    assert sum(1 for spec in transfer.STRATEGIES if spec.preprocessor == "target_fit") == 1


def test_head_only_arms_freeze_exactly_the_encoder(prepared, pretrained):
    head_only = transfer.strategy("feature_extract")
    model = transfer.build_model(head_only, prepared.n_features, 11, pretrained)
    assert model.trainable == [False, False, True]
    assert model.n_trainable_parameters == 13

    full = transfer.build_model(transfer.strategy("scratch"), prepared.n_features, 11, pretrained)
    assert full.trainable == [True, True, True]


def test_build_model_loads_the_pretrained_encoder_bit_for_bit(prepared, pretrained):
    model = transfer.build_model(
        transfer.strategy("feature_extract"), prepared.n_features, 11, pretrained
    )
    donor = pretrained["supervised"].encoder_parameters()
    for (donor_w, donor_b), (got_w, got_b) in zip(donor, model.encoder_parameters(2)):
        assert np.array_equal(donor_w, got_w)
        assert np.array_equal(donor_b, got_b)


def test_scratch_and_pretrained_arms_start_from_different_weights(prepared, pretrained):
    scratch = transfer.build_model(
        transfer.strategy("scratch"), prepared.n_features, 11, pretrained
    )
    pretrained_model = transfer.build_model(
        transfer.strategy("feature_extract"), prepared.n_features, 11, pretrained
    )
    assert transfer.encoder_hash(scratch) != transfer.encoder_hash(pretrained_model)


def test_feature_extraction_leaves_the_encoder_untouched(prepared, pretrained):
    run = transfer.run_strategy(
        transfer.strategy("feature_extract"), prepared, 11, pretrained, epochs=8, patience=3
    )
    assert run["frozen_layers_unchanged"] is True
    assert run["encoder_hash_initial"] == run["encoder_hash_final"]
    assert run["encoder_changed"] is False


def test_fine_tuning_does_change_the_encoder(prepared, pretrained):
    run = transfer.run_strategy(
        transfer.strategy("fine_tune"), prepared, 11, pretrained, epochs=8, patience=3
    )
    assert run["encoder_changed"] is True
    assert run["frozen_layers_unchanged"] is True  # nothing is frozen, so vacuously true


def test_label_budget_is_honoured(prepared, pretrained):
    spec = transfer.strategy("scratch")
    for budget in (40, 160):
        run = transfer.run_strategy(
            spec, prepared, 11, pretrained, epochs=3, patience=2, label_budget=budget
        )
        assert run["n_train"] == budget
        assert 0.0 < run["train_positive_rate"] < 1.0


def test_reference_arm_uses_the_whole_training_split(prepared, pretrained):
    run = transfer.run_strategy(
        transfer.strategy("scratch_full"), prepared, 11, pretrained, epochs=3, patience=2
    )
    assert run["n_train"] == len(prepared.splits["train"])
    assert run["n_train"] > config.TARGET_LABEL_BUDGET


def test_same_seed_reproduces_a_run(prepared, pretrained):
    spec = transfer.strategy("scratch")
    first = transfer.run_strategy(spec, prepared, 11, pretrained, epochs=6, patience=3)
    second = transfer.run_strategy(spec, prepared, 11, pretrained, epochs=6, patience=3)
    third = transfer.run_strategy(spec, prepared, 22, pretrained, epochs=6, patience=3)
    assert first["parameters_sha256"] == second["parameters_sha256"]
    assert first["metrics"] == second["metrics"]
    assert first["parameters_sha256"] != third["parameters_sha256"]


def test_metrics_are_well_formed(prepared, pretrained):
    run = transfer.run_strategy(
        transfer.strategy("feature_extract"), prepared, 11, pretrained, epochs=6, patience=3
    )
    for split in ("validation", "test"):
        metrics = run["metrics"][split]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
            assert 0.0 <= metrics[key] <= 1.0, f"{split} {key} out of range"
        assert metrics["n"] == (320)
    assert 0.0 < run["threshold"] < 1.0


def test_run_matrix_returns_one_run_per_arm_and_seed(prepared, pretrained):
    arms = [transfer.strategy("scratch"), transfer.strategy("feature_extract")]
    runs = transfer.run_matrix(
        prepared, pretrained, seeds=[11, 22], strategies=arms, epochs=3, patience=2
    )
    assert len(runs) == 4
    assert {(run["name"], run["seed"]) for run in runs} == {
        ("scratch", 11),
        ("scratch", 22),
        ("feature_extract", 11),
        ("feature_extract", 22),
    }


def test_paired_comparisons_follow_the_declared_controls(small_runs):
    comparisons = transfer.paired_comparisons(small_runs)
    pairs = {(item["treatment"], item["control"]) for item in comparisons}
    assert ("feature_extract", "scratch") in pairs
    assert ("frozen_random", "scratch") in pairs
    assert ("feature_extract", "frozen_random") in pairs
    for item in comparisons:
        assert item["n_pairs"] == 2
        assert item["ci_low"] <= item["mean_difference"] <= item["ci_high"]


def test_learning_curve_covers_every_arm_and_level(prepared, pretrained):
    rows = transfer.run_learning_curve(
        prepared,
        pretrained,
        levels=[40, 160],
        seeds=[11],
        arms=["scratch", "feature_extract"],
        epochs=3,
        patience=2,
    )
    assert len(rows) == 4
    assert {(row["arm"], row["label_budget"]) for row in rows} == {
        ("scratch", 40),
        ("scratch", 160),
        ("feature_extract", 40),
        ("feature_extract", 160),
    }


def test_label_efficiency_comparisons_pair_on_seed(prepared, pretrained):
    rows = transfer.run_learning_curve(
        prepared,
        pretrained,
        levels=[40, 160],
        seeds=[11, 22],
        arms=["scratch", "feature_extract"],
        epochs=3,
        patience=2,
    )
    comparisons = transfer.label_efficiency_comparisons(rows)
    assert [item["label_budget"] for item in comparisons] == [40, 160]
    for item in comparisons:
        assert item["n_pairs"] == 2
        assert item["contrast"] == "label_efficiency"


def test_arm_summary_reports_the_cheap_and_expensive_arms(small_runs):
    summary = {row["name"]: row for row in transfer.arm_summary(small_runs)}
    assert summary["feature_extract"]["trainable_parameters"] == 13
    assert summary["scratch"]["trainable_parameters"] > 600
    assert summary["feature_extract"]["n_seeds"] == 2
    for row in summary.values():
        assert row["all_frozen_layers_unchanged"] is True


def test_unknown_strategy_is_refused():
    with pytest.raises(KeyError):
        transfer.strategy("magic")
