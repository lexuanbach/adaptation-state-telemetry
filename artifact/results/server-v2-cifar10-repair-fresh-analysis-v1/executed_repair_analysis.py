#!/usr/bin/env python3
"""Evaluate the post-result benign-tail repair with explicit provenance."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from neuralops.core import (
    EXTERNAL_FEATURES,
    INTERNAL_FEATURES,
    _bootstrap_events,
    canonical_hash,
    event_scores,
    file_sha256,
    lead_time_and_false_alarms,
    normalize_by_calibration,
    paired_event_deltas,
)
from neuralops.repair import BenignTailFusion


def parse_seeds(value: str) -> list[int]:
    seeds: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if "-" in part:
            start, stop = (int(item) for item in part.split("-", 1))
            seeds.extend(range(start, stop + 1))
        elif part:
            seeds.append(int(part))
    if not seeds or len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("seeds must be a non-empty unique list/range")
    return seeds


def load_traces(path: Path, config: dict, label: str) -> pd.DataFrame:
    traces = pd.read_csv(path)
    expected = canonical_hash(config)
    if set(traces.config_hash.unique()) != {expected}:
        raise RuntimeError(f"{label} trace/config hash mismatch")
    return normalize_by_calibration(
        traces,
        EXTERNAL_FEATURES + INTERNAL_FEATURES,
        int(config["calibration_batches"]),
    )


def supervised_probability(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> np.ndarray:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
    )
    model.fit(train[features], train.future_incident)
    return model.predict_proba(test[features])[:, 1]


def paired_macro_delta(
    family_events: dict[str, pd.DataFrame], draws: int = 2000
) -> dict[str, float]:
    rng = np.random.default_rng(20260904)
    estimates: list[float] = []
    point_deltas: list[float] = []
    prepared = {}
    for family, events in family_events.items():
        scores = events.pivot(index="run_id", columns="monitor", values="event_score")
        metadata = events.drop_duplicates("run_id").set_index("run_id").loc[scores.index]
        labels = metadata.event_label.to_numpy()
        point_deltas.append(
            average_precision_score(labels, scores["combined-benign-tail"])
            - average_precision_score(labels, scores["external-only"])
        )
        prepared[family] = (scores, metadata, metadata.cluster_id.unique())
    for _ in range(draws):
        family_deltas = []
        for scores, metadata, clusters in prepared.values():
            sampled = clusters[rng.integers(0, len(clusters), len(clusters))]
            take = np.concatenate([
                np.flatnonzero(metadata.cluster_id.to_numpy() == cluster)
                for cluster in sampled
            ])
            labels = metadata.event_label.to_numpy()[take]
            if np.unique(labels).size < 2:
                break
            family_deltas.append(
                average_precision_score(
                    labels, scores["combined-benign-tail"].to_numpy()[take]
                )
                - average_precision_score(
                    labels, scores["external-only"].to_numpy()[take]
                )
            )
        if len(family_deltas) == len(prepared):
            estimates.append(float(np.mean(family_deltas)))
    return {
        "two_family_mean_delta": float(np.mean(point_deltas)),
        "two_family_mean_delta_ci_low": float(np.quantile(estimates, 0.025)),
        "two_family_mean_delta_ci_high": float(np.quantile(estimates, 0.975)),
        "bootstrap_draws": len(estimates),
    }


def scored_events(
    frame: pd.DataFrame, score: np.ndarray, config: dict, monitor: str
) -> pd.DataFrame:
    return event_scores(
        frame,
        score,
        int(config["future_horizon"]),
        int(config["fault_batch"]),
    ).assign(monitor=monitor)


def metric(events: pd.DataFrame) -> dict[str, object]:
    y = events.event_label.to_numpy()
    score = events.event_score.to_numpy()
    return {
        "monitor": events.monitor.iloc[0],
        "event_auprc": average_precision_score(y, score),
        "event_auroc": roc_auc_score(y, score),
        "n_events": len(events),
        "n_incident_events": int(y.sum()),
        **_bootstrap_events(events),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--development-traces", type=Path, required=True)
    parser.add_argument("--evaluation-traces", type=Path, required=True)
    parser.add_argument("--evaluation-seeds", type=parse_seeds, required=True)
    parser.add_argument(
        "--evidence-status",
        choices=["retrospective-diagnostic", "fresh-replication"],
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.config.open() as handle:
        config = yaml.safe_load(handle)
    development_all = load_traces(args.development_traces, config, "development")
    evaluation_all = load_traces(args.evaluation_traces, config, "evaluation")
    development = development_all[
        development_all.seed.isin(config["development_seeds"])
    ].copy()
    evaluation = evaluation_all[evaluation_all.seed.isin(args.evaluation_seeds)].copy()
    if set(development.seed.unique()) != set(config["development_seeds"]):
        raise RuntimeError("development traces do not contain every registered development seed")
    if set(evaluation.seed.unique()) != set(args.evaluation_seeds):
        raise RuntimeError("evaluation traces do not contain every requested evaluation seed")
    if set(config["development_seeds"]).intersection(args.evaluation_seeds):
        raise RuntimeError("development and evaluation seeds overlap")
    if evaluation.future_incident.nunique() < 2:
        raise RuntimeError("evaluation requires incident and non-incident examples")

    benign_development = development[
        development.scenario.str.startswith("benign_")
    ]
    repair = BenignTailFusion(INTERNAL_FEATURES).fit(benign_development)
    benign = evaluation.scenario.str.startswith("benign_")
    event_frames: list[pd.DataFrame] = []
    scenario_records: list[dict[str, object]] = []
    primary_family_events: dict[str, pd.DataFrame] = {}

    for held_scenario in [
        value for value in config["scenarios"] if not value.startswith("benign_")
    ]:
        train = development[development.scenario.ne(held_scenario)]
        test = evaluation[benign | evaluation.scenario.eq(held_scenario)]
        probabilities = {
            "external-only": supervised_probability(train, test, EXTERNAL_FEATURES),
            "combined-original": supervised_probability(
                train, test, EXTERNAL_FEATURES + INTERNAL_FEATURES
            ),
        }
        probabilities["oneclass-only"] = repair.anomaly_tail(test)
        probabilities["combined-benign-tail"] = repair.fuse(
            probabilities["combined-original"],
            probabilities["external-only"],
            test,
        )
        held_events: list[pd.DataFrame] = []
        for name, probability in probabilities.items():
            events = scored_events(test, probability, config, name).assign(
                held_out=held_scenario
            )
            record = {"held_out": held_scenario, **metric(events)}
            scenario_records.append(record)
            held_events.append(events)
            event_frames.append(events)
        paired = pd.concat(held_events, ignore_index=True)
        if held_scenario in {"lr_spike", "state_corruption"}:
            primary_family_events[held_scenario] = paired
        for reference in ("external-only", "combined-original"):
            deltas = paired_event_deltas(paired, reference=reference, draws=2000)
            for row in deltas.to_dict(orient="records"):
                if row["monitor"] == "combined-benign-tail":
                    for record in scenario_records:
                        if (
                            record["held_out"] == held_scenario
                            and record["monitor"] == "combined-benign-tail"
                        ):
                            prefix = "delta_vs_external" if reference == "external-only" else "delta_vs_original"
                            record[f"{prefix}_estimate"] = row["event_auprc_delta"]
                            record[f"{prefix}_ci_low"] = row["ci_low"]
                            record[f"{prefix}_ci_high"] = row["ci_high"]

    overall_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0),
    ).fit(development[EXTERNAL_FEATURES + INTERNAL_FEATURES], development.future_incident)
    original_development_probability = overall_model.predict_proba(
        development[EXTERNAL_FEATURES + INTERNAL_FEATURES]
    )[:, 1]
    original_evaluation_probability = overall_model.predict_proba(
        evaluation[EXTERNAL_FEATURES + INTERNAL_FEATURES]
    )[:, 1]
    repaired_evaluation_probability = repair.fuse(
        original_evaluation_probability,
        external_evaluation_probability := supervised_probability(
            development, evaluation, EXTERNAL_FEATURES
        ),
        evaluation,
    )
    overall_events = pd.concat([
        scored_events(evaluation, external_evaluation_probability, config, "external-only"),
        scored_events(evaluation, original_evaluation_probability, config, "combined-original"),
        scored_events(evaluation, repaired_evaluation_probability, config, "combined-benign-tail"),
    ], ignore_index=True)
    overall_metrics = pd.DataFrame([
        metric(events)
        for _, events in overall_events.groupby("monitor", sort=False)
    ])
    overall_deltas = []
    for reference in ("external-only", "combined-original"):
        delta = paired_event_deltas(overall_events, reference=reference, draws=2000)
        delta.insert(0, "reference_for_gate", reference)
        overall_deltas.append(delta)

    threshold = float(np.quantile(
        original_development_probability[development.future_incident.to_numpy() == 0],
        0.99,
    ))
    horizon = int(config["future_horizon"])
    original_lead, original_false_rate, original_recall = lead_time_and_false_alarms(
        evaluation, original_evaluation_probability, threshold, horizon
    )
    repaired_lead, repaired_false_rate, repaired_recall = lead_time_and_false_alarms(
        evaluation, repaired_evaluation_probability, threshold, horizon
    )

    scenario_frame = pd.DataFrame(scenario_records)
    primary_repairs = scenario_frame[
        scenario_frame.held_out.isin(["lr_spike", "state_corruption"])
        & scenario_frame.monitor.eq("combined-benign-tail")
    ]
    macro = paired_macro_delta(primary_family_events)
    original_auprc = float(overall_metrics.loc[
        overall_metrics.monitor.eq("combined-original"), "event_auprc"
    ].iloc[0])
    repaired_auprc = float(overall_metrics.loc[
        overall_metrics.monitor.eq("combined-benign-tail"), "event_auprc"
    ].iloc[0])
    transfer_gate = bool(
        (primary_repairs.delta_vs_external_estimate >= 0).all()
        and macro["two_family_mean_delta_ci_low"] > 0
    )
    nondegradation_gate = bool(repaired_auprc >= original_auprc - 0.02)
    false_alarm_gate = bool(repaired_false_rate - original_false_rate <= 25.0)
    primary_summary = {
        **macro,
        "original_combined_event_auprc": original_auprc,
        "repaired_combined_event_auprc": repaired_auprc,
        "event_auprc_change": repaired_auprc - original_auprc,
        "operating_threshold": threshold,
        "original_false_alarms_per_10000": original_false_rate,
        "repaired_false_alarms_per_10000": repaired_false_rate,
        "false_alarm_increase_per_10000": repaired_false_rate - original_false_rate,
        "original_detected_event_recall": original_recall,
        "repaired_detected_event_recall": repaired_recall,
        "original_median_lead_batches": original_lead,
        "repaired_median_lead_batches": repaired_lead,
        "transfer_gate": transfer_gate,
        "nondegradation_gate": nondegradation_gate,
        "false_alarm_gate": false_alarm_gate,
        "all_primary_gates_pass": transfer_gate and nondegradation_gate and false_alarm_gate,
    }

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    executed_analysis = output / "executed_repair_analysis.py"
    executed_module = output / "executed_repair_module.py"
    executed_analysis.write_bytes(Path(__file__).resolve().read_bytes())
    repair_module_path = Path(inspect.getfile(BenignTailFusion)).resolve()
    executed_module.write_bytes(repair_module_path.read_bytes())
    scenario_frame.to_csv(
        output / "repair_scenario_transfer.csv", index=False
    )
    pd.concat(event_frames, ignore_index=True).to_csv(
        output / "repair_event_scores.csv", index=False
    )
    overall_events.to_csv(output / "repair_overall_event_scores.csv", index=False)
    overall_metrics.to_csv(output / "repair_overall_metrics.csv", index=False)
    pd.concat(overall_deltas, ignore_index=True).to_csv(
        output / "repair_overall_deltas.csv", index=False
    )
    (output / "repair_primary_summary.json").write_text(
        json.dumps(primary_summary, indent=2)
    )
    specification = {
        **repair.specification(),
        "evidence_status": args.evidence_status,
        "development_seeds": config["development_seeds"],
        "evaluation_seeds": args.evaluation_seeds,
        "fusion": "maximum(supervised combined probability, geometric mean of persistent benign-tail alarm and external risk)",
        "selection_rule": "fixed from benign development sample count",
    }
    (output / "repair_specification.json").write_text(
        json.dumps(specification, indent=2)
    )
    source = {
        "config": str(args.config.resolve()),
        "config_sha256": file_sha256(args.config),
        "canonical_config_hash": canonical_hash(config),
        "development_traces": str(args.development_traces.resolve()),
        "development_trace_sha256": file_sha256(args.development_traces),
        "evaluation_traces": str(args.evaluation_traces.resolve()),
        "evaluation_trace_sha256": file_sha256(args.evaluation_traces),
        "executed_analysis_sha256": file_sha256(executed_analysis),
        "executed_repair_module_sha256": file_sha256(executed_module),
        "evidence_status": args.evidence_status,
    }
    (output / "analysis_source.json").write_text(json.dumps(source, indent=2))
    warning = (
        "RETROSPECTIVE DIAGNOSTIC: thresholds or design were conceived after this split was observed; "
        "do not report as confirmatory repair evidence.\n"
        if args.evidence_status == "retrospective-diagnostic"
        else "FRESH REPLICATION: interpret only under the dated repair registration and integrity checks.\n"
    )
    (output / "EVIDENCE_STATUS").write_text(warning)
    print(json.dumps({
        "status": "complete",
        "evidence_status": args.evidence_status,
        "output": str(output),
        "repair": specification,
        "primary_summary": primary_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
