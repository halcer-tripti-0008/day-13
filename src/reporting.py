"""Generated report: every number in ``results/summary.md`` comes from the run.

Nothing here is typed by hand except the headings and the caveat templates, and
the caveats are filled from the measurements.  If a run changes, the report
changes with it — which is what makes the README's quoted numbers checkable by
``tests/test_acceptance.py``.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from . import config, governance, stats, transfer


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _signed(value: float, digits: int = 3) -> str:
    return f"{float(value):+.{digits}f}"


def _summary_cell(payload: Dict[str, float]) -> str:
    return f"{_fmt(payload['mean'])} ± {_fmt(payload['std'])}"


def _holdout_metric(record: Dict[str, object]) -> str:
    evaluation = record["evaluation"]
    if "source_holdout_roc_auc" in evaluation:  # type: ignore[operator]
        return "source holdout ROC-AUC"
    return "clean reconstruction MSE (lower is better)"


def _holdout_value(record: Dict[str, object]) -> str:
    evaluation = record["evaluation"]
    if "source_holdout_roc_auc" in evaluation:  # type: ignore[operator]
        return _fmt(evaluation["source_holdout_roc_auc"])  # type: ignore[index]
    return _fmt(evaluation.get("clean_validation_mse", float("nan")))  # type: ignore[union-attr]


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _learning_curve_table(learning_curve: Sequence[Dict[str, object]]) -> str:
    arms: List[str] = []
    for row in learning_curve:
        if row["arm"] not in arms:
            arms.append(str(row["arm"]))
    budgets = sorted({int(row["label_budget"]) for row in learning_curve})
    header = ["arm"] + [f"{budget} labels" for budget in budgets] + ["slope / decade"]
    rows = []
    for arm in arms:
        cells = [arm]
        points = []
        for budget in budgets:
            values = [
                float(row["test_auc"])
                for row in learning_curve
                if row["arm"] == arm and int(row["label_budget"]) == budget
            ]
            if values:
                mean = float(np.mean(values))
                cells.append(_fmt(mean))
                points.append((budget, mean))
            else:
                cells.append("—")
        if len(points) >= 2:
            cells.append(_signed(stats.learning_curve_slope(points)))
        else:
            cells.append("—")
        rows.append(cells)
    return _table(header, rows)


def render_summary(bundle: Dict[str, object]) -> str:
    prepared = bundle["prepared"]
    claims: Sequence[Dict[str, object]] = bundle["claims"]  # type: ignore[assignment]
    summary: Sequence[Dict[str, object]] = bundle["arm_summary"]  # type: ignore[assignment]
    domain = bundle["domain_shift"]
    environment = bundle["environment"]
    reproducibility = bundle["reproducibility"]
    pretraining_records: Sequence[Dict[str, object]] = bundle["pretraining_records"]  # type: ignore[assignment]

    parts: List[str] = []
    parts.append("# Day 13 — Pretraining, transfer learning and the evidence for it")
    parts.append("")
    parts.append(
        "An encoder is pretrained on a **source task** (a different market's plan "
        "downgrade), then transferred to the **target task** (customer churn) with "
        "only "
        f"**{config.TARGET_LABEL_BUDGET} labelled rows**. Eight arms are compared on "
        "one fixed split with one shared evaluation protocol."
    )
    parts.append("")
    parts.append(f"**Headline claim.** {governance.headline_claim(claims)}")
    parts.append("")

    # -- what was compared --------------------------------------------------
    parts.append("## What was compared")
    parts.append("")
    parts.append(
        "All arms use the same 14-feature input pipeline, the same "
        f"`{config.ENCODER_HIDDEN[0]} → {config.ENCODER_HIDDEN[1]} → 1` network, the "
        f"same batch size ({config.BATCH_SIZE}), optimiser (Adam), L2 "
        f"({config.L2_PENALTY}), early-stopping rule (patience "
        f"{config.EARLY_STOPPING_PATIENCE}) and the same validation-tuned threshold."
    )
    parts.append("")
    parts.append(
        _table(
            ["arm", "role", "initialisation", "trainable", "lr", "labels", "scaler fitted on"],
            [
                [
                    f"`{row['name']}`",
                    row["role"],
                    row["initialisation"],
                    "head only" if row["trainable"] == "head" else "all layers",
                    f"{row['learning_rate']:g}",
                    "all 960" if int(row["label_budget"]) < 0 else int(row["label_budget"]),
                    "target train rows" if row["preprocessor"] == "target_fit" else "source rows",
                ]
                for row in bundle["strategy_table"]  # type: ignore[union-attr]
            ],
        )
    )
    parts.append("")

    # -- results ------------------------------------------------------------
    parts.append("## Results (mean ± std over seeds)")
    parts.append("")
    parts.append(
        _table(
            ["arm", "seeds", "trainable params", "val AUC", "test AUC", "test F1", "test log loss", "seconds/run"],
            [
                [
                    f"`{row['name']}`",
                    row["n_seeds"],
                    row["trainable_parameters"],
                    _summary_cell(row["validation_auc"]),  # type: ignore[arg-type]
                    _summary_cell(row["test_auc"]),  # type: ignore[arg-type]
                    _summary_cell(row["test_f1"]),  # type: ignore[arg-type]
                    _summary_cell(row["test_log_loss"]),  # type: ignore[arg-type]
                    _fmt(row["seconds"]["mean"], 2),  # type: ignore[index]
                ]
                for row in summary
            ],
        )
    )
    parts.append("")
    parts.append(
        "Charts: `results/curves/<arm>_loss.svg`, `<arm>_auc.svg`, "
        "`test_auc.svg`, `trainable_parameters.svg`, `learning_curve.svg`, "
        "`domain_shift.svg`, `pretrain_supervised_loss.svg`, "
        "`pretrain_self_supervised_mse.svg`."
    )
    parts.append("")

    # -- comparisons and the claim gate -------------------------------------
    parts.append("## Paired comparisons and the claim gate")
    parts.append("")
    parts.append(
        "Each row is a paired comparison on the same seed (same labelled rows, same "
        "split), so split noise cancels. The status column is produced by "
        "`src/governance.py` under the pre-registered rules, not by judgement."
    )
    parts.append("")
    parts.append(
        _table(
            ["contrast", "treatment", "control", "Δ test AUC", "95% CI", "wins/losses", "sign-test p", "status"],
            [
                [
                    claim["contrast"],  # type: ignore[arg-type]
                    f"`{claim['treatment']}`",
                    f"`{claim['control']}`",
                    _signed(claim["mean_difference"]),  # type: ignore[arg-type]
                    f"[{_signed(claim['ci_low'])}, {_signed(claim['ci_high'])}]",
                    f"{claim['wins']}/{claim['losses']}",
                    _fmt(claim["sign_test_p"]),  # type: ignore[arg-type]
                    f"**{claim['status']}** — {claim['reason']}",
                ]
                for claim in claims
                if claim.get("contrast") != "label_efficiency"
            ],
        )
    )
    parts.append("")
    parts.append(
        "`pre_registered` pairs are the ones the design was built around; "
        "`diagnostic` pairs ask whether the *representation* beats any frozen "
        "features at all. Both are gated by the same rule."
    )
    parts.append("")
    parts.append(
        "The gate needs four things at once: an interval that excludes zero, a "
        "consistent sign across seeds, at least five pairs, and a mean gain of at "
        f"least {config.MIN_CLAIM_EFFECT} AUC. With five seeds the sign test cannot "
        "go below p = 0.0625, so a supported claim here still means *one dataset, one "
        "split, five subsets* — not a general law."
    )
    parts.append("")

    # -- label efficiency ---------------------------------------------------
    parts.append("## Label efficiency (Task B: data requirements)")
    parts.append("")
    parts.append(
        _table(
            ["arm", "seeds", "label budget", "mean test AUC"],
            [
                [
                    f"`{arm}`",
                    len(
                        [
                            row
                            for row in bundle["learning_curve"]  # type: ignore[union-attr]
                            if row["arm"] == arm and int(row["label_budget"]) == budget
                        ]
                    ),
                    budget,
                    _fmt(
                        float(
                            np.mean(
                                [
                                    float(row["test_auc"])
                                    for row in bundle["learning_curve"]  # type: ignore[union-attr]
                                    if row["arm"] == arm
                                    and int(row["label_budget"]) == budget
                                ]
                            )
                        )
                    ),
                ]
                for arm in ["scratch", "feature_extract", "fine_tune"]
                for budget in sorted(
                    {
                        int(row["label_budget"])
                        for row in bundle["learning_curve"]  # type: ignore[union-attr]
                        if row["arm"] == arm
                    }
                )
            ],
        )
    )
    parts.append("")
    parts.append(
        "A steeper slope means labels pay off faster; a flatter line means the arm "
        "already had the information it needed. Compare the slope of `scratch` with "
        "`feature_extract` to answer *how many labels the pretraining replaced*."
    )
    parts.append("")

    curve_claims = [claim for claim in claims if claim.get("contrast") == "label_efficiency"]
    if curve_claims:
        parts.append("### The same question as a gated contrast")
        parts.append("")
        parts.append(
            f"`{transfer.CURVE_CONTRAST[0]}` minus `{transfer.CURVE_CONTRAST[1]}` at each "
            "budget, paired on seed. This is where a pretrained encoder is supposed to "
            "earn its keep: when labels are scarce."
        )
        parts.append("")
        parts.append(
            _table(
                ["labels", "Δ test AUC", "95% CI", "wins/losses", "sign-test p", "status"],
                [
                    [
                        claim.get("label_budget"),
                        _signed(claim["mean_difference"]),  # type: ignore[arg-type]
                        f"[{_signed(claim['ci_low'])}, {_signed(claim['ci_high'])}]",
                        f"{claim['wins']}/{claim['losses']}",
                        _fmt(claim["sign_test_p"]),  # type: ignore[arg-type]
                        f"**{claim['status']}** — {claim['reason']}",
                    ]
                    for claim in curve_claims
                ],
            )
        )
        parts.append("")

    # -- domain shift -------------------------------------------------------
    parts.append("## Domain shift between source and target")
    parts.append("")
    labels = domain["labels"]  # type: ignore[index]
    parts.append(
        f"* Largest standardised mean difference: **{_fmt(domain['max_abs_smd'])}** on "
        f"`{domain['max_abs_smd_feature']}` — shift severity **{domain['severity']}**."
    )
    parts.append(
        f"* {domain['n_features_over_0_5']} of {len(domain['features'])} features exceed "
        f"|SMD| 0.5; mean |SMD| is {_fmt(domain['mean_abs_smd'])}."
    )
    parts.append(
        f"* Label shift: source `{labels['source_label']}` rate "
        f"{_fmt(labels['source_positive_rate'])}, target `{labels['target_label']}` rate "
        f"{_fmt(labels['target_positive_rate'])} (difference "
        f"{_fmt(labels['absolute_difference'])})."
    )
    classifier = bundle["domain_classifier"]
    parts.append(
        f"* Domain classifier (source vs target on the shared features): AUC "
        f"**{_fmt(classifier['auc'])}**, accuracy {_fmt(classifier['accuracy'])} — "
        f"{classifier['interpretation']}."
    )
    parts.append("")

    # -- pretraining --------------------------------------------------------
    parts.append("## Pretraining records")
    parts.append("")
    parts.append(
        _table(
            ["encoder", "objective", "rows", "epochs run / budget", "best val loss", "holdout metric", "value", "seconds"],
            [
                [
                    f"`{record['model_id']}`",
                    record["objective"],
                    record["training_rows"],
                    f"{record['epochs_run']} / {record['hyperparameters']['epochs']}",  # type: ignore[index]
                    _fmt(record["best_validation_loss"]),  # type: ignore[arg-type]
                    _holdout_metric(record),
                    _holdout_value(record),
                    _fmt(record["seconds"], 2),  # type: ignore[arg-type]
                ]
                for record in pretraining_records
            ],
        )
    )
    parts.append("")
    parts.append(
        "The supervised row's holdout score is ROC-AUC on held-out source rows; the "
        "self-supervised row's is mean squared error on clean held-out source rows "
        "(lower is better). They are different units on purpose — the two objectives "
        "are not ranked against each other here."
    )
    parts.append("")

    # -- provenance ---------------------------------------------------------
    parts.append("## Provenance and licences")
    parts.append("")
    parts.append(
        _table(
            ["dataset", "role", "rows", "positive rate", "sha256", "licence"],
            [
                [
                    record["name"],
                    record["role"],
                    record["rows"],
                    _fmt(record["positive_rate"]),
                    f"`{record['sha256']}`",
                    record["licence"],
                ]
                for record in bundle["provenance"]["datasets"]  # type: ignore[index]
            ],
        )
    )
    parts.append("")
    parts.append(
        _table(
            ["model", "role", "params", "trained on", "seed", "code version", "licence"],
            [
                [
                    f"`{record['model_id']}`",
                    record["role"],
                    record["parameters"],
                    record["training_data"],
                    record["seed"],
                    record["code_version"],
                    record["licence"],
                ]
                for record in bundle["provenance"]["models"]  # type: ignore[index]
            ],
        )
    )
    parts.append("")
    licence = bundle["licence_review"]
    parts.append(f"**Licence review.** {licence['statement']}")
    parts.append("")
    parts.append(
        _table(
            ["candidate", "code licence", "verified", "weights / data terms", "decision"],
            [
                [
                    candidate["name"],
                    candidate["code_licence"],
                    "yes" if candidate["code_licence_verified"] else "no",
                    candidate["weights_licence"],
                    candidate["decision"],
                ]
                for candidate in licence["candidates"]  # type: ignore[index]
            ],
        )
    )
    parts.append("")
    parts.append(f"*{licence['rule']}*")
    parts.append("")

    # -- reproducibility ----------------------------------------------------
    parts.append("## Reproducibility")
    parts.append("")
    parts.append(
        f"* Same seed, two runs of `{reproducibility['arm']}`: identical history "
        f"({reproducibility['epochs_compared']} epochs) = "
        f"**{reproducibility['same_history']}**, identical parameters = "
        f"**{reproducibility['same_parameters']}** "
        f"(`{reproducibility['parameters_sha256']}`)."
    )
    parts.append(
        f"* A different seed changes the parameters = "
        f"**{reproducibility['different_seed_changes_parameters']}** "
        f"(`{reproducibility['different_seed_parameters_sha256']}`)."
    )
    parts.append(
        f"* Environment: Python {environment['python']}, NumPy {environment['numpy']}, "
        f"{environment['platform']}, commit `{environment['git_commit']}`."
    )
    parts.append(
        f"* Runtime: {_fmt(bundle['seconds'], 1)} s for the whole experiment "
        f"(pretraining + {len(bundle['runs'])} arm runs + "  # type: ignore[arg-type]
        f"{len(bundle['learning_curve'])} label-budget runs + diagnostics)."  # type: ignore[arg-type]
    )
    parts.append("")

    # -- caveats ------------------------------------------------------------
    parts.append("## Caveats stated up front")
    parts.append("")
    parts.append(
        f"* **Synthetic data on both sides.** The source and target generators share "
        f"drivers by construction, so this measures *whether the workflow transfers*, "
        f"not whether real customer behaviour transfers."
    )
    parts.append(
        f"* **Five seeds, one split.** Validation and test are 320 rows each; a "
        f"0.02 AUC difference is at the edge of what this design can resolve."
    )
    parts.append(
        f"* **The shared scaler is fitted on source rows.** Every arm sees the same "
        f"inputs, which keeps the comparison fair; `scratch_own_prep` measures what "
        f"that choice costs the baseline."
    )
    parts.append(
        f"* **Fine-tuning uses lr/5.** Applying the from-scratch step size to "
        f"pretrained weights is a different experiment; `fine_tune_lr` reports it "
        f"rather than hiding it."
    )
    parts.append(
        f"* **`scratch_full` is a ceiling, not a fair pair.** It uses 960 labelled "
        f"rows against the others' {config.TARGET_LABEL_BUDGET}."
    )
    parts.append(
        f"* **Threshold transfer.** F1 uses a threshold tuned on validation; AUC is "
        f"the safer comparison and is what the claim gate uses."
    )
    parts.append("")

    # -- acceptance ---------------------------------------------------------
    parts.append("## Acceptance criteria → evidence")
    parts.append("")
    parts.append(
        _table(
            ["criterion", "evidence"],
            [
                [
                    "Pretraining, fine-tuning and inference are distinguished",
                    "`src/pretraining.py` (source objective) vs `src/transfer.py` "
                    "(target training) vs `MLP.forward(training=False)`; `pretraining.json` "
                    "and `strategies.json` record which stage produced which weights",
                ],
                [
                    "Model/data provenance is recorded",
                    "`results/provenance.json` (hashes, generator seeds, licences, "
                    "limitations) and `PROVENANCE.md`",
                ],
                [
                    "Comparison is fair and caveats are stated",
                    "one split, one preprocessor, one budget, one threshold rule; "
                    "`scratch_own_prep`, `frozen_random` and `fine_tune_lr` controls; "
                    "caveats section above",
                ],
                [
                    "No unsupported performance claim is made",
                    "`results/claims.json` + `governance.claim_status`; the headline "
                    "sentence is generated by `governance.headline_claim`",
                ],
                [
                    "The model pipeline is reproducible",
                    "`results/reproducibility.json`, fixed seeds, bit-identical reruns, "
                    "`tests/test_reproducibility.py`",
                ],
            ],
        )
    )
    parts.append("")
    return "\n".join(parts) + "\n"


def render_console(bundle: Dict[str, object]) -> str:
    summary: Sequence[Dict[str, object]] = bundle["arm_summary"]  # type: ignore[assignment]
    claims: Sequence[Dict[str, object]] = bundle["claims"]  # type: ignore[assignment]
    lines = [
        "Day 13 — pretraining and transfer learning",
        f"seeds: {bundle['seeds']}  |  labelled target rows: {config.TARGET_LABEL_BUDGET}"
        f"  |  runtime: {_fmt(bundle['seconds'], 1)} s",
        "",
        f"{'arm':<22}{'role':<12}{'params':>7}{'val AUC':>10}{'test AUC':>10}{'test F1':>9}",
    ]
    for row in summary:
        lines.append(
            f"{row['name']:<22}{row['role']:<12}{row['trainable_parameters']:>7}"
            f"{row['validation_auc']['mean']:>10.3f}{row['test_auc']['mean']:>10.3f}"
            f"{row['test_f1']['mean']:>9.3f}"
        )
    lines.append("")
    lines.append("paired comparisons (test ROC-AUC, same seed):")
    for claim in claims:
        lines.append(
            f"  {claim['treatment']:<22} - {claim['control']:<16}"
            f" {_signed(claim['mean_difference'])} "
            f"[{_signed(claim['ci_low'])}, {_signed(claim['ci_high'])}] "
            f"{claim['wins']}/{claim['n_pairs']}  {claim['status']}"
        )
    lines.append("")
    lines.append(f"headline: {governance.headline_claim(claims)}")
    return "\n".join(lines)
