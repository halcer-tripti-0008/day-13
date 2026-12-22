"""Artifact writer: JSON/CSV records, per-run histories, models and SVG charts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from . import reporting, svgplot

HISTORY_FIELDS = [
    "epoch",
    "train_loss",
    "validation_loss",
    "train_loss_batch_mean",
    "train_accuracy",
    "validation_accuracy",
    "validation_f1",
    "validation_roc_auc",
    "learning_rate",
]

RUN_FIELDS = [
    "name",
    "role",
    "seed",
    "n_train",
    "trainable_parameters",
    "frozen_layers",
    "learning_rate",
    "epochs_run",
    "best_epoch",
    "best_validation_loss",
    "final_train_loss",
    "final_validation_loss",
    "gap",
    "validation_auc",
    "validation_f1",
    "test_auc",
    "test_f1",
    "test_log_loss",
    "threshold",
    "seconds",
    "parameters_sha256",
    "frozen_layers_unchanged",
]


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _history_csv(run: Dict[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for row in run["history"]:  # type: ignore[union-attr]
            writer.writerow(
                {
                    key: f"{row[key]:.6f}" if isinstance(row[key], float) else row[key]
                    for key in HISTORY_FIELDS
                }
            )
    return path


def _clean_run(run: Dict[str, object]) -> Dict[str, object]:
    return {key: value for key, value in run.items() if key not in ("model", "history")}


def _mean_curve(runs: Sequence[Dict[str, object]], key: str) -> List[tuple]:
    """Average one history column across seeds, epoch by epoch."""
    length = max(len(run["history"]) for run in runs)  # type: ignore[arg-type]
    points: List[tuple] = []
    for epoch in range(1, length + 1):
        values = [
            float(run["history"][epoch - 1][key])  # type: ignore[index]
            for run in runs
            if len(run["history"]) >= epoch  # type: ignore[arg-type]
        ]
        if values:
            points.append((epoch, float(np.mean(values))))
    return points


def _save_arm_charts(arm_runs: Sequence[Dict[str, object]], curves_dir: Path) -> None:
    name = str(arm_runs[0]["name"])
    svgplot.line_chart(
        curves_dir / f"{name}_loss.svg",
        [
            {
                "name": "train_loss",
                "points": _mean_curve(arm_runs, "train_loss"),
                "color": "#1f4e79",
            },
            {
                "name": "validation_loss",
                "points": _mean_curve(arm_runs, "validation_loss"),
                "color": "#c00000",
            },
        ],
        title=f"{name} — loss curves (mean of {len(arm_runs)} seeds)",
        x_label="epoch",
        y_label="binary cross-entropy",
    )
    svgplot.line_chart(
        curves_dir / f"{name}_auc.svg",
        [
            {
                "name": "validation_roc_auc",
                "points": _mean_curve(arm_runs, "validation_roc_auc"),
                "color": "#6a1b9a",
            },
            {
                "name": "validation_f1",
                "points": _mean_curve(arm_runs, "validation_f1"),
                "color": "#2e7d32",
            },
        ],
        title=f"{name} — validation scores (mean of {len(arm_runs)} seeds)",
        x_label="epoch",
        y_label="score",
        y_bounds=(0.0, 1.0),
    )


def _save_pretraining_charts(pretrained: Dict[str, object], curves_dir: Path) -> None:
    supervised = pretrained["supervised"]
    svgplot.line_chart(
        curves_dir / "pretrain_supervised_loss.svg",
        [
            {
                "name": "source train loss",
                "points": [(int(row["epoch"]), row["train_loss"]) for row in supervised.history],
                "color": "#1f4e79",
            },
            {
                "name": "source validation loss",
                "points": [
                    (int(row["epoch"]), row["validation_loss"]) for row in supervised.history
                ],
                "color": "#c00000",
            },
        ],
        title="Supervised pretraining on the source task",
        x_label="epoch",
        y_label="binary cross-entropy",
    )
    autoencoder = pretrained["self_supervised"]
    svgplot.line_chart(
        curves_dir / "pretrain_self_supervised_mse.svg",
        [
            {
                "name": "denoised validation MSE",
                "points": [
                    (int(row["epoch"]), row["validation_loss"]) for row in autoencoder.history
                ],
                "color": "#ef6c00",
            },
            {
                "name": "clean validation MSE",
                "points": [
                    (int(row["epoch"]), row["clean_validation_loss"])
                    for row in autoencoder.history
                ],
                "color": "#00838f",
                "dashed": True,
            },
        ],
        title="Self-supervised pretraining (denoising autoencoder)",
        x_label="epoch",
        y_label="mean squared error",
    )


def _save_learning_curve_chart(
    learning_curve: Sequence[Dict[str, object]], curves_dir: Path
) -> None:
    arms = []
    for row in learning_curve:
        if row["arm"] not in arms:
            arms.append(row["arm"])
    colors = ["#c00000", "#1f4e79", "#2e7d32", "#6a1b9a"]
    series: List[Dict[str, object]] = []
    for index, arm in enumerate(arms):
        budgets = sorted(
            {int(row["label_budget"]) for row in learning_curve if row["arm"] == arm}
        )
        points = []
        for budget in budgets:
            values = [
                float(row["test_auc"])
                for row in learning_curve
                if row["arm"] == arm and int(row["label_budget"]) == budget
            ]
            points.append((budget, float(np.mean(values))))
        series.append(
            {
                "name": arm,
                "points": points,
                "color": colors[index % len(colors)],
                "dashed": arm != arms[0],
            }
        )
    svgplot.line_chart(
        curves_dir / "learning_curve.svg",
        series,
        title="Test ROC-AUC against the number of labelled target rows",
        x_label="labelled target rows (log scale in the report table)",
        y_label="test ROC-AUC",
        width=860,
        height=470,
        y_bounds=(0.5, 1.0),
    )


def _save_summary_charts(bundle: Dict[str, object], curves_dir: Path) -> None:
    summary: Sequence[Dict[str, object]] = bundle["arm_summary"]  # type: ignore[assignment]
    names = [str(row["name"]) for row in summary]
    svgplot.bar_chart(
        curves_dir / "test_auc.svg",
        names,
        [
            {
                "name": "validation AUC",
                "values": [row["validation_auc"]["mean"] for row in summary],  # type: ignore[index]
                "color": "#1f4e79",
            },
            {
                "name": "test AUC",
                "values": [row["test_auc"]["mean"] for row in summary],  # type: ignore[index]
                "color": "#c00000",
            },
        ],
        title="ROC-AUC by arm (mean of seeds)",
        y_label="ROC-AUC",
        width=1040,
        height=470,
        y_max=1.0,
    )
    svgplot.bar_chart(
        curves_dir / "trainable_parameters.svg",
        names,
        [
            {
                "name": "trainable parameters",
                "values": [row["trainable_parameters"] for row in summary],  # type: ignore[index]
                "color": "#2e7d32",
            }
        ],
        title="How much of the network each arm actually trains",
        y_label="parameters updated",
        width=1040,
        height=470,
    )
    shift: Sequence[Dict[str, float]] = bundle["domain_shift"]["features"]  # type: ignore[index]
    svgplot.bar_chart(
        curves_dir / "domain_shift.svg",
        [str(row["feature"]) for row in shift],
        [
            {
                "name": "|standardised mean difference|",
                "values": [row["abs_smd"] for row in shift],
                "color": "#ef6c00",
            }
        ],
        title="Covariate shift: target vs source, per standardised feature",
        y_label="|SMD|",
        width=1040,
        height=470,
    )


def _runs_csv(runs: Sequence[Dict[str, object]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "name": run["name"],
                    "role": run["role"],
                    "seed": run["seed"],
                    "n_train": run["n_train"],
                    "trainable_parameters": run["trainable_parameters"],
                    "frozen_layers": run["frozen_layers"],
                    "learning_rate": run["strategy"]["learning_rate"],  # type: ignore[index]
                    "epochs_run": run["training"]["epochs_run"],  # type: ignore[index]
                    "best_epoch": run["training"]["best_epoch"],  # type: ignore[index]
                    "best_validation_loss": f"{run['training']['best_validation_loss']:.6f}",  # type: ignore[index]
                    "final_train_loss": f"{run['training']['final_train_loss']:.6f}",  # type: ignore[index]
                    "final_validation_loss": f"{run['training']['final_validation_loss']:.6f}",  # type: ignore[index]
                    "gap": f"{run['training']['gap']:.6f}",  # type: ignore[index]
                    "validation_auc": f"{run['metrics']['validation']['roc_auc']:.6f}",  # type: ignore[index]
                    "validation_f1": f"{run['metrics']['validation']['f1']:.6f}",  # type: ignore[index]
                    "test_auc": f"{run['metrics']['test']['roc_auc']:.6f}",  # type: ignore[index]
                    "test_f1": f"{run['metrics']['test']['f1']:.6f}",  # type: ignore[index]
                    "test_log_loss": f"{run['metrics']['test']['log_loss']:.6f}",  # type: ignore[index]
                    "threshold": f"{run['threshold']:.2f}",
                    "seconds": f"{run['training']['seconds']:.3f}",  # type: ignore[index]
                    "parameters_sha256": run["parameters_sha256"],
                    "frozen_layers_unchanged": run["frozen_layers_unchanged"],
                }
            )
    return path


def _learning_curve_csv(rows: Sequence[Dict[str, object]], path: Path) -> Path:
    fields = [
        "arm",
        "label_budget",
        "seed",
        "validation_auc",
        "test_auc",
        "test_f1",
        "trainable_parameters",
        "epochs_run",
        "seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{row[key]:.6f}" if isinstance(row[key], float) else row[key]
                    for key in fields
                }
            )
    return path


def save_bundle(bundle: Dict[str, object], results_dir: Path) -> None:
    results_dir = Path(results_dir)
    for directory in (
        results_dir,
        results_dir / "history",
        results_dir / "curves",
        results_dir / "model",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    # Remove stale artifacts so the committed bundle always describes this run.
    for old in (results_dir / "history").glob("*.csv"):
        old.unlink()
    for old in (results_dir / "curves").glob("*.svg"):
        old.unlink()
    for old in (results_dir / "model").glob("*"):
        if old.is_file():
            old.unlink()

    runs: Sequence[Dict[str, object]] = bundle["runs"]  # type: ignore[assignment]
    for run in runs:
        _history_csv(run, results_dir / "history" / f"{run['name']}_seed{run['seed']}.csv")

    grouped: Dict[str, List[Dict[str, object]]] = {}
    for run in runs:
        grouped.setdefault(str(run["name"]), []).append(run)
    for arm_runs in grouped.values():
        _save_arm_charts(arm_runs, results_dir / "curves")

    _save_pretraining_charts(bundle["pretrained"], results_dir / "curves")  # type: ignore[arg-type]
    if bundle["learning_curve"]:
        _save_learning_curve_chart(bundle["learning_curve"], results_dir / "curves")  # type: ignore[arg-type]
    _save_summary_charts(bundle, results_dir / "curves")

    _runs_csv(runs, results_dir / "strategies.csv")
    _learning_curve_csv(bundle["learning_curve"], results_dir / "learning_curve.csv")  # type: ignore[arg-type]

    _write_json(
        results_dir / "strategies.json",
        {
            "seeds": bundle["seeds"],
            "run_config": bundle["run_config"],
            "strategies": bundle["strategy_table"],
            "dataset": bundle["prepared"].to_dict(),  # type: ignore[union-attr]
            "runs": [_clean_run(run) for run in runs],
            "arm_summary": bundle["arm_summary"],
            "seconds": bundle["seconds"],
        },
    )
    _write_json(results_dir / "comparisons.json", bundle["comparisons"])
    _write_json(results_dir / "claims.json", bundle["claims"])
    _write_json(results_dir / "learning_curve.json", bundle["learning_curve"])
    _write_json(results_dir / "domain_shift.json", bundle["domain_shift"])
    _write_json(results_dir / "pretraining.json", bundle["pretraining_records"])
    _write_json(results_dir / "provenance.json", bundle["provenance"])
    _write_json(results_dir / "licence_review.json", bundle["licence_review"])
    _write_json(results_dir / "environment.json", bundle["environment"])
    _write_json(results_dir / "reproducibility.json", bundle["reproducibility"])

    # Pretrained encoders, so the transferred weights are inspectable.
    for key, result in bundle["pretrained"].items():  # type: ignore[union-attr]
        result.model.save(results_dir / "model" / f"encoder_{key}.npz")
        _write_json(
            results_dir / "model" / f"encoder_{key}.json",
            {
                "model_id": f"day13-encoder-{key}",
                "layer_sizes": result.model.layer_sizes,
                "hidden_activation": result.model.hidden_activation,
                "output_activation": result.model.output_activation,
                "encoder_layers": result.encoder_layers,
                "seed": result.model.seed,
                "objective": result.objective,
                "record": result.to_dict(),
            },
        )

    headline = next(
        run for run in runs if run["name"] == bundle["headline_arm"]  # type: ignore[comparison-overlap]
    )
    headline["model"].save(results_dir / "model" / "target_model.npz")
    _write_json(
        results_dir / "model" / "target_model.json",
        {
            "arm": headline["name"],
            "seed": headline["seed"],
            "layer_sizes": headline["model"].layer_sizes,
            "trainable": headline["model"].trainable,
            "threshold": headline["threshold"],
            "parameters_sha256": headline["parameters_sha256"],
            "strategy": headline["strategy"],
            "metrics": headline["metrics"],
            "n_train": headline["n_train"],
        },
    )

    (results_dir / "summary.md").write_text(reporting.render_summary(bundle), encoding="utf-8")
    (results_dir / "run_output.txt").write_text(
        reporting.render_console(bundle) + "\n\n" + reporting.render_summary(bundle),
        encoding="utf-8",
    )
