"""The transfer-learning experiment: eight arms, one shared evaluation.

Every arm is a point on the same axis — how much of the network is allowed to
learn from the 160 labelled target rows, and where its starting weights came
from:

===================  ==============  ===============  ==========================
arm                  initialisation  trainable        what it isolates
===================  ==============  ===============  ==========================
``scratch``          random          all 3 layers     the baseline
``scratch_own_prep`` random          all 3 layers     cost of the shared scaler
``frozen_random``    random          head only        "frozen features" alone
``feature_extract``  supervised      head only        the representation's value
``fine_tune``        supervised      all 3, lr/5      the representation, adapted
``self_supervised``  autoencoder     head only        a different objective
``fine_tune_lr``     supervised      all 3, lr        lr sensitivity (not primary)
``scratch_full``     random          all 3, 960 rows  the ceiling (not a fair pair)
===================  ==============  ===============  ==========================

Held constant across the first seven: the split, the validation and test rows,
the encoder widths, the batch size, the optimiser, the early-stopping rule, the
checkpoint rule, the threshold rule and the seed list.  What changes is the
initialisation, the trainable mask and — for fine-tuning only — the learning
rate, because applying a from-scratch step size to pretrained weights is a
different (and usually worse) experiment, not a fairer one.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config, data, metrics, pretraining, stats, training
from .nn import MLP
from .pretraining import PretrainResult

Array = np.ndarray


# ---------------------------------------------------------------------------
# Strategy table
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Strategy:
    name: str
    role: str  # primary | control | sensitivity | reference
    initialisation: str  # scratch | supervised | self_supervised
    trainable: str  # all | head
    learning_rate: float
    label_budget: int  # -1 means "the full target training split"
    preprocessor: str  # shared | target_fit
    description: str
    control: Optional[str] = None

    @property
    def freeze_layers(self) -> int:
        return config.ENCODER_LAYERS if self.trainable == "head" else 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "initialisation": self.initialisation,
            "trainable": self.trainable,
            "frozen_layers": self.freeze_layers,
            "learning_rate": self.learning_rate,
            "label_budget": self.label_budget,
            "preprocessor": self.preprocessor,
            "description": self.description,
            "control": self.control,
        }


STRATEGIES: List[Strategy] = [
    Strategy(
        name="scratch",
        role="primary",
        initialisation="scratch",
        trainable="all",
        learning_rate=config.LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="shared",
        description="random init, every layer trained on the 160 labelled target rows",
    ),
    Strategy(
        name="feature_extract",
        role="primary",
        initialisation="supervised",
        trainable="head",
        learning_rate=config.LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="shared",
        description="supervised source encoder frozen, output layer trained",
        control="scratch",
    ),
    Strategy(
        name="fine_tune",
        role="primary",
        initialisation="supervised",
        trainable="all",
        learning_rate=config.FINE_TUNE_LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="shared",
        description="supervised source encoder as init, every layer trained at lr/5",
        control="scratch",
    ),
    Strategy(
        name="self_supervised",
        role="primary",
        initialisation="self_supervised",
        trainable="head",
        learning_rate=config.LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="shared",
        description="denoising-autoencoder encoder frozen, output layer trained",
        control="scratch",
    ),
    Strategy(
        name="frozen_random",
        role="control",
        initialisation="scratch",
        trainable="head",
        learning_rate=config.LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="shared",
        description="random encoder frozen, output layer trained (no pretraining at all)",
        control="scratch",
    ),
    Strategy(
        name="scratch_own_prep",
        role="control",
        initialisation="scratch",
        trainable="all",
        learning_rate=config.LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="target_fit",
        description="as scratch, but the scaler is fitted on the target training rows",
        control="scratch",
    ),
    Strategy(
        name="fine_tune_lr",
        role="sensitivity",
        initialisation="supervised",
        trainable="all",
        learning_rate=config.LEARNING_RATE,
        label_budget=config.TARGET_LABEL_BUDGET,
        preprocessor="shared",
        description="as fine_tune but at the from-scratch learning rate",
        control="fine_tune",
    ),
    Strategy(
        name="scratch_full",
        role="reference",
        initialisation="scratch",
        trainable="all",
        learning_rate=config.LEARNING_RATE,
        label_budget=-1,
        preprocessor="shared",
        description="random init on all 960 target training rows (ceiling, not a fair pair)",
    ),
]

STRATEGY_BY_NAME = {strategy.name: strategy for strategy in STRATEGIES}

#: Arms that may appear in a headline claim (fair pairs only).
PRIMARY_ARMS = [strategy.name for strategy in STRATEGIES if strategy.role == "primary"]

#: Pairs that are not a strategy's own declared control but answer a question the
#: report needs: is the *representation* worth anything beyond "frozen"?  These
#: are labelled diagnostic, and the report says so.
EXTRA_COMPARISONS = [
    ("feature_extract", "frozen_random"),
    ("self_supervised", "frozen_random"),
]

#: The contrast the label-efficiency sweep is built around.
CURVE_CONTRAST = ("feature_extract", "scratch")

#: Arms drawn in the learning-curve sweep, in label-efficiency order.
CURVE_ARMS = ["scratch", "feature_extract", "fine_tune"]


def strategy(name: str) -> Strategy:
    if name not in STRATEGY_BY_NAME:
        raise KeyError(f"unknown strategy {name!r}; known: {sorted(STRATEGY_BY_NAME)}")
    return STRATEGY_BY_NAME[name]


# ---------------------------------------------------------------------------
# Prepared data
# ---------------------------------------------------------------------------
@dataclass
class PreparedData:
    target_rows: List[data.Row]
    target_labels: Array
    source_rows: List[data.Row]
    source_labels: Array
    splits: Dict[str, List[int]]
    shared_preprocessor: data.Preprocessor
    target_preprocessor: data.Preprocessor
    X_source: Array
    X_target_train: Array
    X_target_validation: Array
    X_target_test: Array
    y_target_train: Array
    y_target_validation: Array
    y_target_test: Array
    X_target_train_own: Array
    X_target_validation_own: Array
    X_target_test_own: Array
    fingerprints: Dict[str, str] = field(default_factory=dict)
    shift: List[Dict[str, float]] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        return int(self.X_target_train.shape[1])

    def matrices(self, preprocessor: str) -> Dict[str, Array]:
        if preprocessor == "shared":
            return {
                "train": self.X_target_train,
                "validation": self.X_target_validation,
                "test": self.X_target_test,
            }
        if preprocessor == "target_fit":
            return {
                "train": self.X_target_train_own,
                "validation": self.X_target_validation_own,
                "test": self.X_target_test_own,
            }
        raise ValueError(f"unknown preprocessor {preprocessor!r}")

    def split_summary(self) -> Dict[str, Dict[str, float]]:
        y = self.target_labels
        return {
            name: data.stratified_counts(y, indices)
            for name, indices in self.splits.items()
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "target_rows": len(self.target_rows),
            "source_rows": len(self.source_rows),
            "n_features": self.n_features,
            "feature_names": self.shared_preprocessor.feature_names,
            "target_positive_rate": float(np.mean(self.target_labels)),
            "source_positive_rate": float(np.mean(self.source_labels)),
            "split_summary": self.split_summary(),
            "fingerprints": self.fingerprints,
            "shared_preprocessor": self.shared_preprocessor.to_dict(),
            "target_preprocessor": self.target_preprocessor.to_dict(),
        }


def prepare(
    target_path=config.TARGET_DATA_PATH,
    source_path=config.SOURCE_DATA_PATH,
    seed: int = config.DATASET_SEED,
) -> PreparedData:
    """Load both datasets, fit the input pipeline, and build every matrix once.

    The split is drawn **before** the preprocessor is fitted, and the shared
    preprocessor is fitted on **source rows only** — no target row, labelled or
    not, contributes to the scaling that the frozen encoder sees.
    """
    target_rows = data.ensure_target_dataset(target_path)
    source_rows = data.ensure_source_dataset(source_path)
    target_labels = data.labels(target_rows, config.TARGET_COLUMN)
    source_labels = data.labels(source_rows, config.SOURCE_TARGET_COLUMN)

    splits = data.stratified_split_indices(target_labels, seed=seed)
    train_rows = data.subset(target_rows, splits["train"])

    shared = data.Preprocessor().fit(source_rows, fitted_on="source pretraining corpus")
    own = data.Preprocessor().fit(train_rows, fitted_on="target training split")

    X_target_all = shared.transform(target_rows)
    X_target_all_own = own.transform(target_rows)

    def take(matrix: Array, indices: Sequence[int]) -> Array:
        return matrix[list(indices)]

    prepared = PreparedData(
        target_rows=target_rows,
        target_labels=target_labels,
        source_rows=source_rows,
        source_labels=source_labels,
        splits=splits,
        shared_preprocessor=shared,
        target_preprocessor=own,
        X_source=shared.transform(source_rows),
        X_target_train=take(X_target_all, splits["train"]),
        X_target_validation=take(X_target_all, splits["validation"]),
        X_target_test=take(X_target_all, splits["test"]),
        y_target_train=take(target_labels, splits["train"]),
        y_target_validation=take(target_labels, splits["validation"]),
        y_target_test=take(target_labels, splits["test"]),
        X_target_train_own=take(X_target_all_own, splits["train"]),
        X_target_validation_own=take(X_target_all_own, splits["validation"]),
        X_target_test_own=take(X_target_all_own, splits["test"]),
        fingerprints={
            "target": data.file_fingerprint(target_path),
            "source": data.file_fingerprint(source_path),
        },
    )
    prepared.shift = data.domain_shift_table(
        prepared.X_source, prepared.X_target_train, shared.feature_names
    )
    return prepared


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def parameter_hash(model: MLP) -> str:
    return hashlib.sha256(np.ascontiguousarray(model.get_params()).tobytes()).hexdigest()[:16]


def encoder_hash(model: MLP, n_layers: int = config.ENCODER_LAYERS) -> str:
    digest = hashlib.sha256()
    for W, b in model.encoder_parameters(n_layers):
        digest.update(np.ascontiguousarray(W).tobytes())
        digest.update(np.ascontiguousarray(b).tobytes())
    return digest.hexdigest()[:16]


def build_model(
    spec: Strategy,
    n_features: int,
    seed: int,
    pretrained: Dict[str, PretrainResult],
) -> MLP:
    """Create the arm's model: architecture, initial weights, trainable mask."""
    model = MLP(
        [n_features] + list(config.ENCODER_HIDDEN) + [1],
        hidden_activation=config.HIDDEN_ACTIVATION,
        output_activation=config.OUTPUT_ACTIVATION,
        seed=seed,
        initialisation=config.INITIALISATION,
    )
    if spec.initialisation in ("supervised", "self_supervised"):
        if spec.initialisation not in pretrained:
            raise KeyError(f"no pretrained encoder {spec.initialisation!r} was supplied")
        model.load_encoder(pretrained[spec.initialisation].encoder_parameters())
    elif spec.initialisation != "scratch":
        raise ValueError(f"unknown initialisation {spec.initialisation!r}")

    if spec.trainable == "head":
        model.freeze_layers(config.ENCODER_LAYERS)
    elif spec.trainable != "all":
        raise ValueError(f"unknown trainable mode {spec.trainable!r}")
    return model


# ---------------------------------------------------------------------------
# One arm, one seed
# ---------------------------------------------------------------------------
def _clean_history(history: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    return [dict(row) for row in history]


def run_strategy(
    spec: Strategy,
    prepared: PreparedData,
    seed: int,
    pretrained: Dict[str, PretrainResult],
    epochs: int = config.EPOCHS,
    patience: int = config.EARLY_STOPPING_PATIENCE,
    label_budget: Optional[int] = None,
) -> Dict[str, object]:
    """Train one arm on one seeded labelled subset and evaluate it once."""
    budget = spec.label_budget if label_budget is None else int(label_budget)
    # Positions inside the target *training* split, not row ids in the CSV: the
    # matrices in PreparedData are already ordered by split.
    positions = list(range(len(prepared.splits["train"])))
    train_positions = (
        positions
        if budget < 0
        else data.label_subset_indices(
            prepared.y_target_train, positions, budget, seed
        )
    )

    matrices = prepared.matrices(spec.preprocessor)
    X_train = matrices["train"][train_positions]
    y_train = prepared.y_target_train[train_positions]
    X_validation = matrices["validation"]
    X_test = matrices["test"]

    model = build_model(spec, prepared.n_features, seed, pretrained)
    frozen_before = [
        (layer.W.copy(), layer.b.copy())
        for layer in model.layers[: spec.freeze_layers]
    ]
    encoder_initial = encoder_hash(model)

    started = time.perf_counter()
    result = training.train_mlp(
        model,
        X_train,
        y_train,
        X_validation,
        prepared.y_target_validation,
        training.TrainingConfig(
            epochs=epochs,
            batch_size=config.BATCH_SIZE,
            learning_rate=spec.learning_rate,
            optimizer=config.OPTIMIZER,
            l2=config.L2_PENALTY,
            dropout=config.DROPOUT,
            patience=patience,
            shuffle=config.SHUFFLE,
            seed=seed,
        ),
    )
    seconds = time.perf_counter() - started

    validation_probabilities = model.predict_proba(X_validation)
    test_probabilities = model.predict_proba(X_test)
    threshold, _ = metrics.choose_threshold(
        prepared.y_target_validation, validation_probabilities
    )

    frozen_unchanged = all(
        np.array_equal(before_w, layer.W) and np.array_equal(before_b, layer.b)
        for (before_w, before_b), layer in zip(
            frozen_before, model.layers[: spec.freeze_layers]
        )
    )

    return {
        "name": spec.name,
        "role": spec.role,
        "seed": seed,
        "description": spec.description,
        "strategy": spec.to_dict(),
        "n_train": int(len(train_positions)),
        "train_positive_rate": float(np.mean(y_train)),
        "trainable_parameters": int(model.n_trainable_parameters),
        "total_parameters": int(model.n_parameters),
        "encoder_parameters": int(
            sum(
                W.size + b.size
                for W, b in model.encoder_parameters(config.ENCODER_LAYERS)
            )
        ),
        "frozen_layers": int(model.n_frozen_layers),
        "frozen_layers_unchanged": bool(frozen_unchanged),
        "initialisation": spec.initialisation,
        "encoder_hash_initial": encoder_initial,
        "encoder_hash_final": encoder_hash(model),
        "encoder_changed": bool(encoder_initial != encoder_hash(model)),
        "threshold": float(threshold),
        "metrics": {
            "validation": metrics.classification_metrics(
                prepared.y_target_validation, validation_probabilities, threshold
            ),
            "test": metrics.classification_metrics(
                prepared.y_target_test, test_probabilities, threshold
            ),
        },
        "training": {
            "epochs_run": int(result.epochs_run),
            "best_epoch": int(result.best_epoch),
            "best_validation_loss": float(result.best_val_loss),
            "stopped_epoch": int(result.stopped_epoch),
            "final_train_loss": float(result.history[-1]["train_loss"]),
            "final_validation_loss": float(result.history[-1]["validation_loss"]),
            "gap": float(
                result.history[-1]["validation_loss"] - result.history[-1]["train_loss"]
            ),
            "seconds": float(seconds),
            "n_batches_per_epoch": int(result.n_batches_per_epoch),
            "early_stopped": bool(result.early_stopped),
        },
        "history": _clean_history(result.history),
        "parameters_sha256": parameter_hash(model),
        "model": model,
    }


# ---------------------------------------------------------------------------
# The matrix and the label-efficiency sweep
# ---------------------------------------------------------------------------
def run_matrix(
    prepared: PreparedData,
    pretrained: Dict[str, PretrainResult],
    seeds: Sequence[int] = config.SEEDS,
    strategies: Sequence[Strategy] = STRATEGIES,
    epochs: int = config.EPOCHS,
    patience: int = config.EARLY_STOPPING_PATIENCE,
) -> List[Dict[str, object]]:
    runs: List[Dict[str, object]] = []
    for spec in strategies:
        for seed in seeds:
            runs.append(
                run_strategy(spec, prepared, int(seed), pretrained, epochs=epochs, patience=patience)
            )
    return runs


def run_learning_curve(
    prepared: PreparedData,
    pretrained: Dict[str, PretrainResult],
    levels: Sequence[int] = config.LABEL_BUDGET_LEVELS,
    seeds: Sequence[int] = config.CURVE_SEEDS,
    arms: Sequence[str] = CURVE_ARMS,
    epochs: int = config.EPOCHS,
    patience: int = config.EARLY_STOPPING_PATIENCE,
) -> List[Dict[str, object]]:
    """Same arms, same seeds, only the number of labels changes."""
    rows: List[Dict[str, object]] = []
    for name in arms:
        spec = strategy(name)
        for budget in levels:
            for seed in seeds:
                run = run_strategy(
                    spec,
                    prepared,
                    int(seed),
                    pretrained,
                    epochs=epochs,
                    patience=patience,
                    label_budget=int(budget),
                )
                rows.append(
                    {
                        "arm": name,
                        "label_budget": int(budget),
                        "seed": int(seed),
                        "validation_auc": float(run["metrics"]["validation"]["roc_auc"]),
                        "test_auc": float(run["metrics"]["test"]["roc_auc"]),
                        "test_f1": float(run["metrics"]["test"]["f1"]),
                        "trainable_parameters": int(run["trainable_parameters"]),
                        "epochs_run": int(run["training"]["epochs_run"]),
                        "seconds": float(run["training"]["seconds"]),
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def runs_by_arm(runs: Sequence[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for run in runs:
        grouped.setdefault(str(run["name"]), []).append(run)
    for name in grouped:
        grouped[name].sort(key=lambda run: int(run["seed"]))
    return grouped


def _metric_series(runs: Sequence[Dict[str, object]], split: str, metric: str) -> List[float]:
    return [float(run["metrics"][split][metric]) for run in runs]  # type: ignore[index]


def arm_summary(runs: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Per-arm means, spreads and cost, ordered like :data:`STRATEGIES`."""
    grouped = runs_by_arm(runs)
    rows: List[Dict[str, object]] = []
    for spec in STRATEGIES:
        arm_runs = grouped.get(spec.name)
        if not arm_runs:
            continue
        validation_auc = _metric_series(arm_runs, "validation", "roc_auc")
        test_auc = _metric_series(arm_runs, "test", "roc_auc")
        test_f1 = _metric_series(arm_runs, "test", "f1")
        rows.append(
            {
                "name": spec.name,
                "role": spec.role,
                "description": spec.description,
                "n_seeds": len(arm_runs),
                "n_train": int(arm_runs[0]["n_train"]),
                "trainable_parameters": int(arm_runs[0]["trainable_parameters"]),
                "frozen_layers": int(arm_runs[0]["frozen_layers"]),
                "learning_rate": spec.learning_rate,
                "validation_auc": stats.summarise(validation_auc),
                "test_auc": stats.summarise(test_auc),
                "test_f1": stats.summarise(test_f1),
                "test_log_loss": stats.summarise(_metric_series(arm_runs, "test", "log_loss")),
                "seconds": stats.summarise(
                    [float(run["training"]["seconds"]) for run in arm_runs]
                ),
                "epochs_run": stats.summarise(
                    [float(run["training"]["epochs_run"]) for run in arm_runs]
                ),
                "gap": stats.summarise([float(run["training"]["gap"]) for run in arm_runs]),
                "all_frozen_layers_unchanged": all(
                    bool(run["frozen_layers_unchanged"]) for run in arm_runs
                ),
            }
        )
    return rows


def paired_comparisons(
    runs: Sequence[Dict[str, object]],
    metric: str = "roc_auc",
    split: str = "test",
    confidence: float = config.CLAIM_CONFIDENCE,
) -> List[Dict[str, object]]:
    """Every declared (treatment, control) pair, matched on seed."""
    grouped = runs_by_arm(runs)
    comparisons: List[Dict[str, object]] = []
    declared = [
        (spec.name, spec.control, "pre_registered")
        for spec in STRATEGIES
        if spec.control is not None
    ] + [(treatment, control, "diagnostic") for treatment, control in EXTRA_COMPARISONS]

    for treatment_name, control_name, contrast in declared:
        if treatment_name not in grouped or control_name not in grouped:
            continue
        treatment = grouped[treatment_name]
        control = grouped[control_name]
        control_by_seed = {int(run["seed"]): run for run in control}
        pairs = [
            (run, control_by_seed[int(run["seed"])])
            for run in treatment
            if int(run["seed"]) in control_by_seed
        ]
        if not pairs:
            continue
        payload = stats.paired_comparison(
            [float(t["metrics"][split][metric]) for t, _ in pairs],  # type: ignore[index]
            [float(c["metrics"][split][metric]) for _, c in pairs],  # type: ignore[index]
            treatment_name=treatment_name,
            control_name=control_name,
            confidence=confidence,
        )
        payload["metric"] = f"{split}_{metric}"
        payload["contrast"] = contrast
        payload["treatment_role"] = strategy(treatment_name).role
        comparisons.append(payload)
    return comparisons


def label_efficiency_comparisons(
    learning_curve: Sequence[Dict[str, object]],
    contrast: Sequence[str] = CURVE_CONTRAST,
    metric: str = "test_auc",
    confidence: float = config.CLAIM_CONFIDENCE,
) -> List[Dict[str, object]]:
    """Paired treatment-vs-control difference at every label budget.

    This is the comparison that answers "how many labels did the pretraining
    replace": at each budget the two arms see exactly the same rows.
    """
    treatment_name, control_name = contrast
    budgets = sorted(
        {
            int(row["label_budget"])
            for row in learning_curve
            if row["arm"] in (treatment_name, control_name)
        }
    )
    comparisons: List[Dict[str, object]] = []
    for budget in budgets:
        def series(arm: str) -> Dict[int, float]:
            return {
                int(row["seed"]): float(row[metric])  # type: ignore[arg-type]
                for row in learning_curve
                if row["arm"] == arm and int(row["label_budget"]) == budget
            }

        treatment = series(treatment_name)
        control = series(control_name)
        seeds = sorted(set(treatment) & set(control))
        if not seeds:
            continue
        payload = stats.paired_comparison(
            [treatment[seed] for seed in seeds],
            [control[seed] for seed in seeds],
            treatment_name=treatment_name,
            control_name=control_name,
            confidence=confidence,
        )
        payload["metric"] = f"{metric}@{budget}_labels"
        payload["contrast"] = "label_efficiency"
        payload["label_budget"] = budget
        payload["treatment_role"] = strategy(treatment_name).role
        comparisons.append(payload)
    return comparisons


# ---------------------------------------------------------------------------
# Reproducibility proof
# ---------------------------------------------------------------------------
def reproducibility_check(
    prepared: PreparedData,
    pretrained: Dict[str, PretrainResult],
    seed: int = config.SEEDS[0],
    epochs: int = config.EPOCHS,
    patience: int = config.EARLY_STOPPING_PATIENCE,
) -> Dict[str, object]:
    """Run one arm twice and compare every epoch and every parameter."""
    spec = strategy("feature_extract")
    first = run_strategy(spec, prepared, seed, pretrained, epochs=epochs, patience=patience)
    second = run_strategy(spec, prepared, seed, pretrained, epochs=epochs, patience=patience)
    different_seed = run_strategy(
        spec, prepared, seed + 1, pretrained, epochs=epochs, patience=patience
    )

    same_history = len(first["history"]) == len(second["history"]) and all(
        abs(a["train_loss"] - b["train_loss"]) == 0.0
        and abs(a["validation_loss"] - b["validation_loss"]) == 0.0
        for a, b in zip(first["history"], second["history"])  # type: ignore[union-attr]
    )
    return {
        "arm": spec.name,
        "seed": seed,
        "epochs_compared": len(first["history"]),  # type: ignore[arg-type]
        "same_history": bool(same_history),
        "same_parameters": bool(
            first["parameters_sha256"] == second["parameters_sha256"]
        ),
        "same_metrics": bool(first["metrics"] == second["metrics"]),
        "different_seed_changes_parameters": bool(
            first["parameters_sha256"] != different_seed["parameters_sha256"]
        ),
        "parameters_sha256": first["parameters_sha256"],
        "different_seed_parameters_sha256": different_seed["parameters_sha256"],
        "test_roc_auc": float(first["metrics"]["test"]["roc_auc"]),  # type: ignore[index]
    }
