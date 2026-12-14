"""Individual model evaluation on aligned validation predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence
import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from src.data_loader import LoadedPrediction
from src.metrics import compute_metrics, metrics_summary_row, per_class_dataframe_rows
from src.visualization import display_labels, plot_confusion_grid


def _safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def evaluate_loaded_predictions(
    predictions: Mapping[str, LoadedPrediction],
    *,
    class_to_idx: Mapping[str, int],
    output_dir: str | Path,
    dpi: int = 300,
    plot: bool = True,
) -> dict:
    """Evaluate every loaded prediction frame and save metrics/figures."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = sorted(set(class_to_idx.values()))
    _, class_names = display_labels(class_to_idx, style="short")

    all_metrics = {}
    summary_rows = []
    per_class_rows = []
    confusion_rows = []
    report_texts = []
    cm_items = {}

    for name, pred in predictions.items():
        frame = pred.frame
        y_true = frame["true_label"].to_numpy(dtype=np.int64)
        y_pred = frame["prediction"].to_numpy(dtype=np.int64)
        metrics = compute_metrics(y_true, y_pred, labels=labels)
        all_metrics[name] = metrics
        summary_rows.append(metrics_summary_row(name, metrics))
        per_class_rows.extend(per_class_dataframe_rows(name, metrics))

        cm = np.asarray(metrics["confusion_matrix"], dtype=int)
        for i, true_cls in enumerate(labels):
            for j, pred_cls in enumerate(labels):
                confusion_rows.append(
                    {
                        "model": name,
                        "true_class": true_cls,
                        "predicted_class": pred_cls,
                        "count": int(cm[i, j]),
                    }
                )
        cm_items[name] = {"y_true": y_true, "y_pred": y_pred}
        report_texts.append(
            "=" * 70
            + f"\n{name}\n"
            + "=" * 70
            + "\n"
            + classification_report(
                y_true,
                y_pred,
                labels=labels,
                target_names=class_names,
                digits=6,
                zero_division=0,
            )
        )

        (out / f"metrics_{_safe_name(name)}.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)
    confusion_df = pd.DataFrame(confusion_rows)

    summary_df.to_csv(out / "individual_metrics_summary.csv", index=False, float_format="%.8f")
    per_class_df.to_csv(out / "individual_metrics_per_class.csv", index=False, float_format="%.8f")
    confusion_df.to_csv(out / "individual_confusion_matrices.csv", index=False)
    (out / "individual_classification_reports.txt").write_text("\n\n".join(report_texts), encoding="utf-8")

    figure_paths = {}
    if plot and cm_items:
        figure_paths = plot_confusion_grid(cm_items, labels, class_names, out / "figures", dpi=dpi)

    return {
        "metrics": all_metrics,
        "summary": summary_df,
        "per_class": per_class_df,
        "confusion": confusion_df,
        "reports_text": "\n\n".join(report_texts),
        "figure_paths": figure_paths,
        "output_dir": out,
    }
