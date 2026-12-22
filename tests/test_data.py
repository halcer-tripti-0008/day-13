"""Datasets, splits, the shared input pipeline and the domain-shift measure."""

from __future__ import annotations

import numpy as np
import pytest

from src import config, data


def test_committed_target_csv_is_deterministic(tmp_path):
    committed = data.ensure_target_dataset()
    regenerated = data.generate_target_dataset(len(committed), config.DATASET_SEED)
    assert [dict(row) for row in committed] == regenerated


def test_committed_source_csv_is_deterministic():
    committed = data.ensure_source_dataset()
    regenerated = data.generate_source_dataset(len(committed), config.SOURCE_DATASET_SEED)
    assert [dict(row) for row in committed] == regenerated
    assert len(committed) == config.SOURCE_DATASET_ROWS


def test_source_label_is_a_different_concept():
    source = data.ensure_source_dataset()
    assert config.SOURCE_TARGET_COLUMN in source[0]
    assert config.TARGET_COLUMN not in source[0]
    rate = float(np.mean([int(row[config.SOURCE_TARGET_COLUMN]) for row in source]))
    assert 0.2 < rate < 0.5, "source base rate should be a real, non-degenerate rate"


def test_split_is_disjoint_stratified_and_stable():
    rows = data.ensure_target_dataset()
    y = data.labels(rows)
    first = data.stratified_split_indices(y, seed=config.DATASET_SEED)
    second = data.stratified_split_indices(y, seed=config.DATASET_SEED)
    assert first == second, "the split must not move between calls"

    sets = {name: set(indices) for name, indices in first.items()}
    assert not sets["train"] & sets["validation"]
    assert not sets["train"] & sets["test"]
    assert not sets["validation"] & sets["test"]
    assert sum(len(indices) for indices in sets.values()) == len(rows)

    overall = float(y.mean())
    for name in ("train", "validation", "test"):
        rate = float(y[first[name]].mean())
        assert abs(rate - overall) < 0.03, f"{name} is not stratified ({rate:.3f} vs {overall:.3f})"


def test_split_never_leaks_test_rows_into_preprocessing():
    """Corrupting every test row must not move the fitted statistics."""
    rows = data.ensure_target_dataset()
    y = data.labels(rows)
    splits = data.stratified_split_indices(y, seed=config.DATASET_SEED)
    train_rows = data.subset(rows, splits["train"])

    clean = data.Preprocessor().fit(train_rows, fitted_on="train")

    corrupted = [dict(row) for row in rows]
    for index in splits["test"]:
        corrupted[index]["monthly_charges"] = "9999.00"
        corrupted[index]["contract"] = "monthly-to-month"
    after = data.Preprocessor().fit(data.subset(corrupted, splits["train"]), fitted_on="train")

    assert clean.stats_ == after.stats_
    assert clean.categories_ == after.categories_
    assert np.array_equal(clean.transform(train_rows), after.transform(train_rows))


def test_label_subset_is_exact_stratified_and_seeded():
    rows = data.ensure_target_dataset()
    y = data.labels(rows)
    splits = data.stratified_split_indices(y, seed=config.DATASET_SEED)
    positions = list(range(len(splits["train"])))
    train_labels = y[splits["train"]]

    first = data.label_subset_indices(train_labels, positions, 160, 11)
    again = data.label_subset_indices(train_labels, positions, 160, 11)
    other = data.label_subset_indices(train_labels, positions, 160, 22)

    assert len(first) == 160
    assert first == again
    assert first != other
    assert len(set(first)) == 160
    positives = int(train_labels[first].sum())
    assert 30 <= positives <= 70, f"stratification produced {positives} positives in 160 rows"
    with pytest.raises(ValueError):
        data.label_subset_indices(train_labels, positions, 10_000, 11)


def test_preprocessor_handles_missing_values_and_unseen_categories():
    rows = data.ensure_target_dataset()
    preprocessor = data.Preprocessor().fit(rows, fitted_on="test")
    matrix = preprocessor.transform(rows)
    assert matrix.shape == (len(rows), preprocessor.n_features)
    assert np.isfinite(matrix).all(), "imputation must remove every NaN"

    unknown = [dict(rows[0])]
    unknown[0]["contract"] = "never_seen_contract"
    encoded = preprocessor.transform(unknown)
    block = preprocessor.feature_names.index(
        f"contract={preprocessor.categories_['contract'][0]}"
    )
    width = len(preprocessor.categories_["contract"])
    assert encoded[0, block : block + width].sum() == 0.0


def test_feature_names_exclude_post_outcome_columns():
    preprocessor = data.Preprocessor().fit(data.ensure_target_dataset(), fitted_on="test")
    names = preprocessor.feature_names
    for column in config.LEAKAGE_COLUMNS:
        assert all(column not in name for name in names)


def test_domain_shift_table_is_zero_for_identical_data():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    table = data.domain_shift_table(matrix, matrix, ["a", "b"])
    assert [row["smd"] for row in table] == [0.0, 0.0]
    assert data.domain_shift_severity([row["smd"] for row in table]) == "negligible"


def test_domain_shift_table_detects_a_large_shift():
    rng = np.random.default_rng(0)
    source = rng.normal(0.0, 1.0, size=(500, 2))
    target = rng.normal(0.0, 1.0, size=(500, 2))
    target[:, 1] += 2.0
    table = data.domain_shift_table(source, target, ["steady", "moved"])
    assert abs(table[0]["smd"]) < 0.2
    assert table[1]["smd"] > 1.5
    assert data.domain_shift_severity([row["smd"] for row in table]) == "large"


@pytest.mark.parametrize(
    "largest,expected",
    [(0.0, "negligible"), (0.19, "negligible"), (0.2, "small"), (0.55, "medium"), (0.9, "large")],
)
def test_domain_shift_severity_bands(largest, expected):
    assert data.domain_shift_severity([0.0, largest]) == expected
