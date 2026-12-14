"""Sample-level and per-class error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from src.prediction_alignment import AlignedPredictions
from src.visualization import short_class_name


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def image_path_for_sample(sample_id: str, dataset_dir: str | Path | None) -> str:
    if dataset_dir is None:
        return ""
    sid = str(sample_id).replace("\\", "/")
    if sid.startswith("dataset_clean/"):
        sid = sid.split("dataset_clean/", 1)[1]
    path = Path(dataset_dir) / sid
    return str(path) if path.is_file() else ""


def build_sample_analysis(
    aligned: AlignedPredictions,
    ensemble_predictions: Mapping[str, Sequence[int]] | None = None,
) -> pd.DataFrame:
    """Return one row per sample with per-model correctness flags."""

    data = {
        "sample_id": aligned.sample_ids,
        "true_label": aligned.y_true,
    }
    correctness = {}
    for model in aligned.models:
        pred = aligned.predictions[model]
        data[f"{model}__prediction"] = pred
        correct = (pred == aligned.y_true).astype(int)
        data[f"{model}__correct"] = correct
        correctness[model] = correct.astype(bool)
    if ensemble_predictions:
        for name, pred in ensemble_predictions.items():
            pred_arr = np.asarray(pred, dtype=np.int64)
            if pred_arr.shape[0] != len(aligned.y_true):
                raise ValueError(f"Ensemble prediction length mismatch for {name}")
            data[f"{name}__prediction"] = pred_arr
            correct = (pred_arr == aligned.y_true).astype(int)
            data[f"{name}__correct"] = correct
            correctness[name] = correct.astype(bool)

    if correctness:
        data["any_model_correct"] = np.logical_or.reduce(list(correctness.values())).astype(int)
        data["all_models_correct"] = np.logical_and.reduce(list(correctness.values())).astype(int)
    return pd.DataFrame(data)


def long_error_records(
    sample_df: pd.DataFrame,
    dataset_dir: str | Path | None = None,
    model_suffix: str = "__prediction",
) -> pd.DataFrame:
    records = []
    pred_cols = [c for c in sample_df.columns if str(c).endswith(model_suffix)]
    for col in pred_cols:
        model = str(col)[: -len(model_suffix)]
        correct_col = f"{model}__correct"
        subset = sample_df.loc[sample_df[correct_col] == 0, ["sample_id", "true_label", col]].copy()
        subset = subset.rename(columns={col: "prediction"})
        subset.insert(0, "model", model)
        subset["correct"] = 0
        subset["image_path"] = subset["sample_id"].map(lambda sid: image_path_for_sample(sid, dataset_dir))
        records.append(subset[["model", "sample_id", "true_label", "prediction", "correct", "image_path"]])
    if not records:
        return pd.DataFrame(columns=["model", "sample_id", "true_label", "prediction", "correct", "image_path"])
    return pd.concat(records, ignore_index=True)


def per_class_error_summary(sample_df: pd.DataFrame, class_to_idx: Mapping[str, int]) -> pd.DataFrame:
    rows = []
    correct_cols = [c for c in sample_df.columns if str(c).endswith("__correct")]
    for col in correct_cols:
        model = str(col).replace("__correct", "")
        for cls_idx, class_name in sorted(class_to_idx.items(), key=lambda kv: kv[1]):
            mask = sample_df["true_label"].to_numpy() == int(class_name)
            support = int(mask.sum())
            errors = int((sample_df.loc[mask, col] == 0).sum()) if support else 0
            rows.append(
                {
                    "model": model,
                    "true_class": int(class_name),
                    "class_name": short_class_name(next(k for k, v in class_to_idx.items() if v == int(class_name))),
                    "support": support,
                    "errors": errors,
                    "error_rate": errors / support if support else np.nan,
                }
            )
    return pd.DataFrame(rows)


def dominant_confusions(error_df: pd.DataFrame, class_to_idx: Mapping[str, int] | None = None) -> pd.DataFrame:
    if error_df.empty:
        return pd.DataFrame(columns=["model", "true_class", "predicted_class", "count", "rate_within_model_errors"])
    df = error_df.copy()
    if class_to_idx is not None:
        idx_to_name = {v: short_class_name(k) for k, v in class_to_idx.items()}
        df["true_name"] = df["true_label"].map(idx_to_name).fillna(df["true_label"].astype(str))
        df["pred_name"] = df["prediction"].map(idx_to_name).fillna(df["prediction"].astype(str))
    else:
        df["true_name"] = df["true_label"].astype(str)
        df["pred_name"] = df["prediction"].astype(str)
    grouped = (
        df.groupby(["model", "true_name", "pred_name"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["model", "count"], ascending=[True, False])
    )
    totals = df.groupby("model").size().rename("model_errors").reset_index()
    grouped = grouped.merge(totals, on="model")
    grouped["rate_within_model_errors"] = grouped["count"] / grouped["model_errors"]
    return grouped.rename(columns={"true_name": "true_class", "pred_name": "predicted_class"})


def model_weakness_comparison(per_class_df: pd.DataFrame) -> pd.DataFrame:
    if per_class_df.empty:
        return per_class_df
    pivot = per_class_df.pivot_table(index="true_class", columns="model", values="error_rate", aggfunc="first")
    numeric = pivot.select_dtypes(include=[np.number])
    pivot["worst_model"] = numeric.idxmax(axis=1)
    pivot["best_model"] = numeric.idxmin(axis=1)
    return pivot.reset_index()


def run_error_analysis(
    aligned: AlignedPredictions,
    output_dir: str | Path,
    dataset_dir: str | Path | None = None,
    class_to_idx: Mapping[str, int] | None = None,
    ensemble_predictions: Mapping[str, Sequence[int]] | None = None,
) -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample_df = build_sample_analysis(aligned, ensemble_predictions=ensemble_predictions)
    sample_df.to_csv(out / "sample_level_predictions.csv", index=False)

    errors = long_error_records(sample_df, dataset_dir=dataset_dir)
    errors.to_csv(out / "misclassified_samples.csv", index=False)

    if class_to_idx is not None:
        per_class = per_class_error_summary(sample_df, class_to_idx)
        per_class.to_csv(out / "per_class_errors.csv", index=False, float_format="%.8f")
        confusions = dominant_confusions(errors, class_to_idx=class_to_idx)
    else:
        per_class = pd.DataFrame()
        confusions = dominant_confusions(errors)
    confusions.to_csv(out / "dominant_confusions.csv", index=False, float_format="%.8f")

    weakness = model_weakness_comparison(per_class) if not per_class.empty else pd.DataFrame()
    if not weakness.empty:
        weakness.to_csv(out / "model_weakness_by_class.csv", index=False, float_format="%.8f")

    lines = [
        "# Error analysis",
        "",
        f"- Samples: {len(sample_df)}",
        f"- Models compared: {', '.join(aligned.models)}",
        f"- Misclassified sample records: {len(errors)}",
        "",
        "## Per-model error counts",
    ]
    for model in aligned.models:
        n_errors = int((sample_df[f"{model}__correct"] == 0).sum())
        lines.append(f"- {model}: {n_errors} / {len(sample_df)}")
    if ensemble_predictions:
        for name in ensemble_predictions:
            n_errors = int((sample_df[f"{name}__correct"] == 0).sum())
            lines.append(f"- {name}: {n_errors} / {len(sample_df)}")
    lines += ["", "## Dominant confusion patterns", ""]
    if not confusions.empty:
        for _, row in confusions.head(12).iterrows():
            lines.append(
                f"- {row['model']}: {row['true_class']} → {row['predicted_class']} ({int(row['count'])}, {row['rate_within_model_errors']:.2%} of model errors)"
            )
    else:
        lines.append("No misclassified samples were found.")
    (out / "error_analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "sample_df": sample_df,
        "errors": errors,
        "per_class": per_class,
        "confusions": confusions,
        "weakness": weakness,
        "report_path": out / "error_analysis_report.md",
    }
