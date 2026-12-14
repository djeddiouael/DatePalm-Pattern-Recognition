"""Validation layer for Phase 5–6 (Ensemble Learning & Evaluation) inputs.

The report distinguishes critical errors (invalid or missing core split/label
data) from expected-but-absent teammate outputs (for example ResNet50
sample-level predictions or stacking OOF files).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pandas as pd

from config.config import PhaseConfig, feature_specs, prediction_specs, stacking_specs
from src.data_loader import (
    LoadedFeature,
    LoadedPrediction,
    SplitData,
    load_feature_specs,
    load_labels_array,
    load_prediction_specs,
    load_split,
)
from src.environment import ResolvedPaths, discover_dataset_dir


@dataclass
class ValidationIssue:
    severity: str  # ERROR | WARNING | INFO
    check: str
    message: str
    source: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(self, severity: str, check: str, message: str, source: str = "", **details):
        self.issues.append(ValidationIssue(severity, check, message, source, details))

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "ERROR"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "WARNING"]

    @property
    def status(self) -> str:
        if self.errors:
            return "FAIL"
        if self.warnings:
            return "PASS_WITH_WARNINGS"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [i.__dict__ for i in self.issues],
        }

    def to_markdown(self) -> str:
        lines = [
            "# Phase 5–6 (Ensemble Learning & Evaluation) Data Validation Report",
            "",
            f"**Status:** `{self.status}`",
            f"**Errors:** {len(self.errors)}",
            f"**Warnings:** {len(self.warnings)}",
            "",
            "| Severity | Check | Source | Message |",
            "|---|---|---|---|",
        ]
        for issue in self.issues:
            msg = issue.message.replace("|", "\\|").replace("\n", "<br>")
            lines.append(f"| {issue.severity} | {issue.check} | {issue.source} | {msg} |")
        return "\n".join(lines) + "\n"

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([i.__dict__ for i in self.issues])


@dataclass
class ValidationBundle:
    paths: ResolvedPaths
    config: PhaseConfig
    report: ValidationReport
    split: SplitData | None = None
    labels: Any = None
    labels_source: str | None = None
    labels_warnings: list[str] = field(default_factory=list)
    dataset_dir: Path | None = None
    predictions: dict[str, LoadedPrediction] = field(default_factory=dict)
    features: dict[str, LoadedFeature] = field(default_factory=dict)
    stacking_inputs: dict[str, LoadedPrediction] = field(default_factory=dict)
    missing_predictions: list[dict[str, Any]] = field(default_factory=list)
    missing_features: list[dict[str, Any]] = field(default_factory=list)
    missing_stacking: list[dict[str, Any]] = field(default_factory=list)


def _is_missing_error(message: str) -> bool:
    return message.startswith("Missing prediction input") or message.startswith("Missing feature input")


def run_validation(paths: ResolvedPaths, cfg: PhaseConfig) -> ValidationBundle:
    report = ValidationReport()
    bundle = ValidationBundle(paths=paths, config=cfg, report=report)

    # Core split
    if paths.split_path is None or not Path(paths.split_path).is_file():
        report.add("ERROR", "split_file", "Official split JSON was not found", str(paths.split_path or ""))
        return bundle
    try:
        bundle.split = load_split(paths.split_path)
        report.add(
            "INFO",
            "split_file",
            "Official split loaded",
            str(bundle.split.path),
            sha256=bundle.split.sha256,
            counts={k: len(v) for k, v in bundle.split.splits.items()},
            class_to_idx=bundle.split.class_to_idx,
        )
    except Exception as exc:
        report.add("ERROR", "split_file", f"Invalid split file: {type(exc).__name__}: {exc}", str(paths.split_path))
        return bundle

    split = bundle.split
    class_names = list(split.class_to_idx)

    eval_split = getattr(cfg, "evaluation_split", "val")
    if eval_split not in ("val", "test"):
        report.add("ERROR", "evaluation_split", f"Unsupported evaluation_split: {eval_split}", "config")
        return bundle
    report.add("INFO", "evaluation_split", f"Base-model predictions evaluated on '{eval_split}' split")

    # Dataset root is optional for metrics/ensemble work but required for image examples.
    bundle.dataset_dir = discover_dataset_dir(
        data_root=paths.data_root,
        repo_root=paths.repo_root,
        class_names=class_names,
        explicit_dataset_dir=paths.dataset_dir,
    )
    if bundle.dataset_dir is None:
        report.add(
            "WARNING",
            "dataset_dir",
            "Image dataset directory was not found; image-level error examples will be unavailable",
            str(paths.data_root or paths.repo_root / "data"),
        )
    else:
        report.add("INFO", "dataset_dir", "Image dataset directory resolved", str(bundle.dataset_dir))

    # Labels — for the test split the authoritative class_idx values from the
    # split JSON are used (val_labels.npy only covers the validation split).
    label_path = paths.labels_path if eval_split == "val" else None
    try:
        bundle.labels, bundle.labels_source, bundle.labels_warnings = load_labels_array(
            label_path, split, eval_split, allow_split_fallback=True
        )
        for warning in bundle.labels_warnings:
            report.add("WARNING", "labels", warning, str(paths.labels_path or "split_json"))
        report.add(
            "INFO",
            "labels",
            f"{eval_split.capitalize()} labels loaded and matched to split",
            bundle.labels_source,
            n_samples=int(bundle.labels.shape[0]),
        )
    except Exception as exc:
        report.add("ERROR", "labels", f"Invalid labels: {type(exc).__name__}: {exc}", str(paths.labels_path or ""))

    # Evaluation-split predictions (val for comparison, test for final stage)
    pred_specs = prediction_specs(cfg.simclr_variant, eval_split)
    preds, missing_preds = load_prediction_specs(
        pred_specs,
        input_roots=paths.input_roots,
        split=split,
        split_name=eval_split,
        cfg=cfg,
    )
    bundle.predictions = preds
    bundle.missing_predictions = missing_preds
    for name, loaded in preds.items():
        report.add(
            "INFO",
            "prediction_loaded",
            f"Prediction input loaded for {name}",
            str(loaded.path),
            alignment_method=loaded.alignment_method,
            has_probabilities=loaded.has_probabilities,
            n_samples=len(loaded.frame),
        )
        for warning in loaded.warnings:
            report.add("WARNING", "prediction_alignment", warning, str(loaded.path))
        if loaded.alignment_method == "positional_unverified":
            report.add(
                "WARNING",
                "prediction_alignment",
                f"{name} uses unverified positional alignment; sample IDs were absent",
                str(loaded.path),
            )
    for item in missing_preds:
        severity = "WARNING" if _is_missing_error(item["error"]) else "ERROR"
        report.add(severity, "prediction_missing", item["error"], item["name"])

    # Feature matrices
    feat_specs = feature_specs()
    feats, missing_feats = load_feature_specs(
        feat_specs,
        input_roots=paths.input_roots,
        split=split,
        split_name="val",
        cfg=cfg,
    )
    bundle.features = feats
    bundle.missing_features = missing_feats
    for name, loaded in feats.items():
        report.add(
            "INFO",
            "feature_loaded",
            f"Feature input loaded for {name}",
            str(loaded.path),
            shape=list(loaded.matrix.shape),
            alignment_method=loaded.alignment_method,
        )
        for warning in loaded.warnings:
            report.add("WARNING", "feature_alignment", warning, str(loaded.path))
    for item in missing_feats:
        severity = "WARNING" if _is_missing_error(item["error"]) else "ERROR"
        report.add(severity, "feature_missing", item["error"], item["name"])

    # Stacking OOF inputs (train split only)
    oof_specs = stacking_specs()
    oof_preds, missing_oof = load_prediction_specs(
        oof_specs,
        input_roots=paths.input_roots,
        split=split,
        split_name="train",
        cfg=cfg,
    )
    bundle.stacking_inputs = oof_preds
    bundle.missing_stacking = missing_oof
    for name, loaded in oof_preds.items():
        report.add(
            "INFO",
            "stacking_oof_loaded",
            f"OOF stacking input loaded for {name}",
            str(loaded.path),
            n_samples=len(loaded.frame),
            has_probabilities=loaded.has_probabilities,
        )
    for item in missing_oof:
        severity = "WARNING" if _is_missing_error(item["error"]) else "ERROR"
        report.add(severity, "stacking_oof_missing", item["error"], item["name"])

    # Cross-checks for loaded predictions
    if bundle.labels is not None and preds:
        expected_n = int(bundle.labels.shape[0])
        for name, loaded in preds.items():
            if len(loaded.frame) != expected_n:
                report.add("ERROR", "prediction_count", f"{name} has {len(loaded.frame)} rows; expected {expected_n}", str(loaded.path))
            if not loaded.frame["sample_id"].is_unique:
                report.add("ERROR", "prediction_ids", f"{name} contains duplicate sample_id values", str(loaded.path))
    if bundle.labels is not None and feats:
        expected_ids = split.ids(eval_split)
        for name, loaded in feats.items():
            if loaded.sample_ids is not None and len(loaded.sample_ids) != len(expected_ids):
                report.add("ERROR", "feature_count", f"{name} feature rows mismatch", str(loaded.path))

    return bundle


def save_validation_report(bundle: ValidationBundle, output_dir: str | Path) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / "data_validation_report.json",
        "markdown": out / "data_validation_report.md",
        "csv": out / "data_validation_issues.csv",
    }
    paths["json"].write_text(json.dumps(bundle.report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    paths["markdown"].write_text(bundle.report.to_markdown(), encoding="utf-8")
    bundle.report.to_dataframe().to_csv(paths["csv"], index=False)
    return paths
