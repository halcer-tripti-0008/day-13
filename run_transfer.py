"""CLI entry point for the Day 13 pretraining / transfer-learning experiment.

    python run_transfer.py                    # full experiment -> results/
    python run_transfer.py --fast             # short smoke run
    python run_transfer.py --only feature_extract
    python run_transfer.py --seeds 11 22 33
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src import artifacts, config, diagnostics, governance, pretraining, transfer

DEFAULT_SEEDS = list(config.SEEDS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="short budgets and two seeds; for smoke testing, not for the report",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="run a single arm (plus its declared control) instead of the matrix",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="seed list (default: the five seeds in src/config.py)",
    )
    parser.add_argument(
        "--skip-curve",
        action="store_true",
        help="skip the label-efficiency sweep",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help=(
            "where to write artifacts (default: results/; --fast defaults to "
            "results_fast/ so a smoke run cannot overwrite the committed evidence)"
        ),
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    seeds = list(args.seeds) if args.seeds else (list(config.FAST_SEEDS) if args.fast else DEFAULT_SEEDS)
    epochs = config.FAST_EPOCHS if args.fast else config.EPOCHS
    patience = config.FAST_PATIENCE if args.fast else config.EARLY_STOPPING_PATIENCE
    pretrain_epochs = config.FAST_PRETRAIN_EPOCHS if args.fast else config.PRETRAIN_EPOCHS

    if args.results_dir:
        results_dir = Path(args.results_dir)
    elif args.fast:
        results_dir = config.ROOT / "results_fast"
    else:
        results_dir = config.RESULTS_DIR

    print("preparing datasets and the shared input pipeline ...", flush=True)
    prepared = transfer.prepare()
    print(
        f"  target {len(prepared.target_rows)} rows, source {len(prepared.source_rows)} rows, "
        f"{prepared.n_features} features after encoding",
        flush=True,
    )

    print("pretraining on the source task ...", flush=True)
    pretrained = pretraining.pretrain_all(
        prepared.X_source, prepared.source_labels, seed=config.PRETRAIN_SEED, epochs=pretrain_epochs
    )
    for name, result in pretrained.items():
        print(
            f"  {name}: {result.epochs_run} epochs, best val loss "
            f"{result.best_val_loss:.4f}, {result.seconds:.2f} s",
            flush=True,
        )

    selected = list(transfer.STRATEGIES)
    if args.only:
        spec = transfer.strategy(args.only)
        wanted = {spec.name}
        if spec.control:
            wanted.add(spec.control)
        selected = [item for item in transfer.STRATEGIES if item.name in wanted]

    print(f"training {len(selected)} arms x {len(seeds)} seeds ...", flush=True)
    runs = transfer.run_matrix(
        prepared, pretrained, seeds=seeds, strategies=selected, epochs=epochs, patience=patience
    )
    print(f"  {len(runs)} runs done", flush=True)

    learning_curve = []
    if not args.skip_curve:
        levels = [40, 160, 640] if args.fast else list(config.LABEL_BUDGET_LEVELS)
        curve_seeds = seeds[:2] if args.fast else list(config.CURVE_SEEDS)
        curve_arms = [name for name in transfer.CURVE_ARMS if name in {run["name"] for run in runs}]
        if curve_arms:
            print(f"label-efficiency sweep: {curve_arms} x {levels} ...", flush=True)
            learning_curve = transfer.run_learning_curve(
                prepared,
                pretrained,
                levels=levels,
                seeds=curve_seeds,
                arms=curve_arms,
                epochs=epochs,
                patience=patience,
            )

    print("measuring the domain shift ...", flush=True)
    domain_shift = diagnostics.shift_summary(prepared)
    domain_classifier = diagnostics.domain_classifier(prepared)

    arm_summary = transfer.arm_summary(runs)
    comparisons = transfer.paired_comparisons(runs) + transfer.label_efficiency_comparisons(
        learning_curve
    )
    claims = governance.audit_claims(comparisons)

    print("reproducibility check ...", flush=True)
    reproducibility = transfer.reproducibility_check(
        prepared, pretrained, seed=seeds[0], epochs=epochs, patience=patience
    )

    environment = governance.environment_record()
    primary = [row for row in arm_summary if row["role"] == "primary"] or arm_summary
    headline_arm = max(primary, key=lambda row: float(row["test_auc"]["mean"]))["name"]  # type: ignore[index]
    headline_run = next(
        run for run in runs if run["name"] == headline_arm and run["seed"] == seeds[0]
    )

    provenance = {
        "datasets": governance.data_provenance(prepared),
        "models": governance.model_provenance(
            pretrained, prepared, environment, target_arm=headline_run
        ),
    }
    pretraining_records = provenance["models"][: len(pretrained)]

    bundle = {
        "seeds": seeds,
        "run_config": {
            "seeds": seeds,
            "epochs": epochs,
            "patience": patience,
            "pretrain_epochs": pretrain_epochs,
            "label_budget": config.TARGET_LABEL_BUDGET,
            "label_budget_levels": config.LABEL_BUDGET_LEVELS,
            "batch_size": config.BATCH_SIZE,
            "encoder_hidden": config.ENCODER_HIDDEN,
            "l2": config.L2_PENALTY,
            "fast": bool(args.fast),
            "only": args.only,
            "skip_curve": bool(args.skip_curve),
            "started_utc": environment["generated_utc"],
            "code_version": environment["git_commit"],
        },
        "strategy_table": [spec.to_dict() for spec in transfer.STRATEGIES],
        "prepared": prepared,
        "pretrained": pretrained,
        "pretraining_records": pretraining_records,
        "runs": runs,
        "arm_summary": arm_summary,
        "comparisons": comparisons,
        "claims": claims,
        "learning_curve": learning_curve,
        "domain_shift": domain_shift,
        "domain_classifier": domain_classifier,
        "provenance": provenance,
        "licence_review": governance.licence_review(),
        "environment": environment,
        "reproducibility": reproducibility,
        "headline_arm": headline_arm,
        "seconds": time.perf_counter() - started,
    }

    artifacts.save_bundle(bundle, results_dir)
    print(f"artifacts written to {results_dir}")
    print()
    print(artifacts.reporting.render_console(bundle))
    return 0


if __name__ == "__main__":
    sys.exit(main())
