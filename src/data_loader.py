"""Data loading and alignment utilities for Phase 5–6 (Ensemble Learning & Evaluation).

The loader never silently reorders samples. Prediction and feature files may
be aligned by explicit sample identifiers, by a validated embedded ground-
truth sequence, or by explicitly enabled positional alignment.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from config.config import InputSpec, PhaseConfig


class DataAlignmentError(ValueError):
    """Raised when sample identifiers or labels cannot be aligned safely."""


@dataclass
class SplitData:
    path: Path
    sha256: str
    payload: dict[str, Any]
    class_to_idx: dict[str, int]
    idx_to_class: dict[int, str]
    splits: dict[str, list[dict[str, Any]]]
    sample_ids: dict[str, list[str]]
    labels: dict[str, np.ndarray]

    def items(self, split_name: str) -> list[dict[str, Any]]:
        return self.splits[split_name]

    def ids(self, split_name: str) -> list[str]:
        return self.sample_ids[split_name]

    def y(self, split_name: str) -> np.ndarray:
        return self.labels[split_name]


@dataclass
class LoadedPrediction:
    model_name: str
    split_name: str
    path: Path
    file_format: str
    frame: pd.DataFrame
    alignment_method: str
    has_probabilities: bool
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedFeature:
    model_name: str
    split_name: str
    path: Path
    file_format: str
    matrix: np.ndarray
    sample_ids: np.ndarray | None
    alignment_method: str
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_path_text(path_text: str) -> str:
    return str(path_text).replace("\\", "/")


def sample_id_from_path(path_text: str, class_to_idx: Mapping[str, int] | None = None) -> str:
    """Return a stable sample identifier relative to the dataset classes.

    Preferred form is ``Class_Name/file.ext``. If the path contains a
    ``dataset_clean`` directory, everything after it is used. Otherwise the
    first path component matching a known class name is used. This avoids
    depending on Google Drive/Kaggle-specific absolute prefixes.
    """

    normalized = _normalize_path_text(path_text).strip()
    parts = [p for p in PurePosixPath(normalized).parts if p not in ("", ".")]
    if not parts:
        raise ValueError("Empty sample path")

    if "dataset_clean" in parts:
        idx = parts.index("dataset_clean")
        relative = parts[idx + 1 :]
        if relative:
            return "/".join(relative)

    if class_to_idx:
        for i, part in enumerate(parts):
            if part in class_to_idx and i + 1 < len(parts):
                return "/".join(parts[i:])

    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return parts[-1]


def _class_name_for_path(path_text: str, class_to_idx: Mapping[str, int]) -> str | None:
    parts = [p for p in PurePosixPath(_normalize_path_text(path_text)).parts if p]
    for part in reversed(parts[:-1]):
        if part in class_to_idx:
            return part
    return None


def _as_int_label(value: Any) -> int | None:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"-?\d+", text):
            return int(text)
    return None


def _label_aliases(class_to_idx: Mapping[str, int]) -> dict[str, int]:
    aliases: dict[str, int] = {}
    for class_name, idx in class_to_idx.items():
        aliases[class_name] = int(idx)
        aliases[class_name.replace("_", " ")] = int(idx)
        lowered = class_name.lower()
        if "brown" in lowered:
            aliases.setdefault("Brown Leaf Spot", int(idx))
        if "healthy" in lowered:
            aliases.setdefault("Healthy", int(idx))
        if "cochineal" in lowered or "white" in lowered:
            aliases.setdefault("White Cochineal", int(idx))
    return aliases


def map_labels(values: Iterable[Any], class_to_idx: Mapping[str, int]) -> np.ndarray:
    """Map integer or textual class labels to canonical integer labels."""

    aliases = _label_aliases(class_to_idx)
    mapped = []
    invalid = []
    for value in values:
        integer = _as_int_label(value)
        if integer is not None and integer in set(class_to_idx.values()):
            mapped.append(integer)
            continue
        if isinstance(value, str):
            key = value.strip()
            if key in aliases:
                mapped.append(aliases[key])
                continue
            lowered = key.lower()
            for alias, idx in aliases.items():
                if alias.lower() == lowered:
                    mapped.append(idx)
                    break
            else:
                invalid.append(value)
                continue
        invalid.append(value)
    if invalid:
        raise DataAlignmentError(
            "Could not map labels to class_to_idx. Invalid values: "
            + ", ".join(repr(v) for v in invalid[:10])
        )
    return np.asarray(mapped, dtype=np.int64)


def load_split(path: str | Path) -> SplitData:
    split_path = Path(path)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    raw = split_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise DataAlignmentError("Split JSON must contain an object")
    if "class_to_idx" not in payload:
        raise DataAlignmentError("Split JSON is missing class_to_idx")

    class_to_idx = {str(k): int(v) for k, v in payload["class_to_idx"].items()}
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    if len(idx_to_class) != len(class_to_idx):
        raise DataAlignmentError("class_to_idx contains duplicate class indices")

    required_splits = ["train", "val"]
    for split_name in required_splits:
        if split_name not in payload or not isinstance(payload[split_name], list) or not payload[split_name]:
            raise DataAlignmentError(f"Split JSON is missing non-empty '{split_name}' list")

    splits: dict[str, list[dict[str, Any]]] = {}
    sample_ids: dict[str, list[str]] = {}
    labels: dict[str, np.ndarray] = {}
    all_ids: set[str] = set()

    for split_name in ("train", "val", "test"):
        items = payload.get(split_name, [])
        if not isinstance(items, list):
            raise DataAlignmentError(f"Split '{split_name}' must be a list")
        splits[split_name] = []
        ids = []
        ys = []
        for i, item in enumerate(items):
            if not isinstance(item, dict) or "path" not in item or "class_idx" not in item:
                raise DataAlignmentError(f"Split '{split_name}' item {i} lacks path/class_idx")
            path_text = str(item["path"])
            class_idx = int(item["class_idx"])
            if class_idx not in idx_to_class:
                raise DataAlignmentError(f"Unknown class_idx {class_idx} in {split_name}[{i}]")
            class_name = _class_name_for_path(path_text, class_to_idx)
            if class_name is None:
                # Fall back to the immediate parent directory.
                parent = PurePosixPath(_normalize_path_text(path_text)).parent.name
                if parent not in class_to_idx:
                    raise DataAlignmentError(
                        f"Cannot determine class folder for {split_name}[{i}]: {path_text}"
                    )
                class_name = parent
            if class_to_idx[class_name] != class_idx:
                raise DataAlignmentError(
                    f"Class/path mismatch for {split_name}[{i}]: path implies "
                    f"{class_name} ({class_to_idx[class_name]}) but class_idx={class_idx}"
                )
            sample_id = sample_id_from_path(path_text, class_to_idx)
            if sample_id in all_ids:
                raise DataAlignmentError(f"Duplicate sample_id across splits: {sample_id}")
            all_ids.add(sample_id)
            ids.append(sample_id)
            ys.append(class_idx)
            splits[split_name].append(dict(item))
        sample_ids[split_name] = ids
        labels[split_name] = np.asarray(ys, dtype=np.int64)

    return SplitData(
        path=split_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        payload=payload,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        splits=splits,
        sample_ids=sample_ids,
        labels=labels,
    )


def load_labels_array(
    path: str | Path | None,
    split: SplitData,
    split_name: str = "val",
    allow_split_fallback: bool = True,
) -> tuple[np.ndarray, str, list[str]]:
    """Load canonical labels, preferably from val_labels.npy.

    Returns (labels, source, warnings). The split JSON is the authoritative
    fallback because it contains the official class_idx for every sample.
    """

    warnings: list[str] = []
    expected = split.y(split_name)
    if path is not None:
        label_path = Path(path)
        if label_path.is_file():
            arr = np.load(label_path, allow_pickle=False)
            arr = np.asarray(arr).reshape(-1)
            if arr.shape[0] != expected.shape[0]:
                raise DataAlignmentError(
                    f"Label file has {arr.shape[0]} rows but {split_name} has {expected.shape[0]}"
                )
            mapped = map_labels(arr, split.class_to_idx)
            if not np.array_equal(mapped, expected):
                raise DataAlignmentError(
                    "Label file does not match the official split labels row-by-row"
                )
            return mapped, str(label_path), warnings
        warnings.append(f"Configured label file not found: {label_path}")

    if allow_split_fallback:
        warnings.append("Using class_idx values from the official split JSON as labels")
        return expected.copy(), "split_json", warnings
    raise FileNotFoundError("No valid label file or split fallback available")


def _find_input_path(spec: InputSpec, input_roots: Sequence[Path]) -> tuple[Path | None, list[Path]]:
    searched: list[Path] = []
    for candidate in spec.candidates:
        candidate_path = Path(candidate)
        if candidate_path.is_absolute():
            searched.append(candidate_path)
            if candidate_path.is_file():
                return candidate_path, searched
            continue
        for root in input_roots:
            path = root / candidate
            searched.append(path)
            if path.is_file():
                return path, searched
    return None, searched


def _file_format(path: Path, requested: str = "auto") -> str:
    suffix = path.suffix.lower()
    if requested != "auto":
        return requested.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".npz":
        return "npz"
    if suffix == ".npy":
        return "npy"
    raise DataAlignmentError(f"Unsupported input extension: {path}")


def _column_lookup(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    lowered = {str(c).lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    for col in df.columns:
        low = str(col).lower()
        if any(token in low for token in ("sample", "image", "path", "file", "id")):
            return str(col)
    return None


def _prediction_column(df: pd.DataFrame, spec: InputSpec) -> str:
    if spec.prediction_column and spec.prediction_column in df.columns:
        return spec.prediction_column
    lowered = {str(c).lower(): str(c) for c in df.columns}
    priority = [
        "prediction",
        "pred",
        "y_pred",
        "y_pred_val",
        "y_pred_oof",
        "oof_pred",
        "simclr_prediction",
        "resnet_prediction",
        "svm_prediction",
        "predicted_label",
        "class",
        "label_pred",
    ]
    for name in priority:
        if name in lowered:
            return lowered[name]
    for col in df.columns:
        low = str(col).lower()
        if "pred" in low and "prob" not in low:
            return str(col)
    raise DataAlignmentError(f"No prediction column found in {spec.name}; columns={list(df.columns)}")


def _probability_columns_csv(
    df: pd.DataFrame,
    spec: InputSpec,
    class_to_idx: Mapping[str, int],
) -> list[tuple[str, int]]:
    """Return probability columns explicitly mapped to canonical class indices."""

    n_classes = len(set(class_to_idx.values()))
    columns = []
    for col in df.columns:
        low = str(col).lower()
        if low.startswith(spec.probability_prefix.lower()) or low.startswith("prob") or "probability" in low:
            columns.append(str(col))
    if not columns:
        return []
    if len(columns) != n_classes:
        raise DataAlignmentError(
            f"Expected {n_classes} probability columns for {spec.name}, found {len(columns)}: {columns}"
        )

    classes = sorted(set(class_to_idx.values()))
    idx_to_name = {v: k for k, v in class_to_idx.items()}
    mapped: dict[int, str] = {}

    for col in columns:
        low = str(col).lower()
        suffix_match = re.search(r"(?:prob(?:ability)?[_\- ]?)(\d+)$", low)
        if suffix_match:
            idx = int(suffix_match.group(1))
            if idx in classes:
                mapped[idx] = col
                continue
        # Class-name columns such as prob_Brown_Leaf_Spot or the raw class name.
        candidate = re.sub(r"^prob(?:ability)?[_\- ]?", "", low).strip()
        for idx in classes:
            class_low = idx_to_name[idx].lower().replace("_", " ")
            candidate_norm = candidate.replace("_", " ")
            if candidate_norm == class_low or candidate == idx_to_name[idx].lower():
                mapped[idx] = col
                break

    if len(mapped) != n_classes:
        # Last resort: accept only an unambiguous numeric suffix ordering.
        suffixes = []
        for col in columns:
            m = re.search(r"(\d+)$", str(col))
            suffixes.append(int(m.group(1)) if m else None)
        if all(s is not None for s in suffixes) and sorted(suffixes) == list(range(n_classes)):
            return [(col, idx) for col, idx in sorted(zip(columns, suffixes), key=lambda x: x[1])]
        raise DataAlignmentError(
            f"Could not map probability columns to classes for {spec.name}: {columns}"
        )

    return [(mapped[idx], idx) for idx in classes]


def _select_npz_array(data: Mapping[str, np.ndarray], n_rows: int, preferred: Sequence[str]) -> tuple[str, np.ndarray]:
    keys = list(data.keys())
    for pref in preferred:
        for key in keys:
            if pref.lower() in key.lower():
                arr = np.asarray(data[key])
                if arr.ndim >= 1 and arr.shape[0] == n_rows:
                    return key, arr
    for key in keys:
        arr = np.asarray(data[key])
        if arr.ndim >= 1 and arr.shape[0] == n_rows:
            return key, arr
    raise DataAlignmentError(f"No array with {n_rows} rows found in NPZ; keys={keys}")


def _npz_prediction(data: Mapping[str, np.ndarray], spec: InputSpec, split_name: str, n_rows: int) -> tuple[str, np.ndarray]:
    preferred = [spec.prediction_column] if spec.prediction_column else []
    if spec.oof_required:
        preferred += ["oof_pred", "y_pred_oof", "out_of_fold", "train_oof"]
    elif split_name == "val":
        preferred += ["y_pred_val", "val_pred", "pred_val", "predictions_val"]
    elif split_name == "train":
        preferred += ["y_pred_train", "train_pred", "pred_train"]
    preferred += ["y_pred", "pred", "prediction", "predictions", "simclr_prediction"]
    return _select_npz_array(data, n_rows, preferred)


def _npz_ids(data: Mapping[str, np.ndarray], n_rows: int) -> tuple[str | None, np.ndarray | None]:
    preferred = ["sample_id", "sample_ids", "ids", "image_ids", "paths", "image_paths", "filenames"]
    for pref in preferred:
        for key in data.keys():
            if pref.lower() in key.lower():
                arr = np.asarray(data[key])
                if arr.shape[0] == n_rows:
                    return key, arr
    return None, None


def _npz_labels(data: Mapping[str, np.ndarray], n_rows: int) -> tuple[str | None, np.ndarray | None]:
    preferred = ["true_label", "y_true", "y_val", "labels", "ground_truth", "class_idx"]
    for pref in preferred:
        for key in data.keys():
            if pref.lower() == key.lower() or pref.lower() in key.lower():
                arr = np.asarray(data[key])
                if arr.ndim == 1 and arr.shape[0] == n_rows:
                    return key, arr
    return None, None


def _npz_probabilities(data: Mapping[str, np.ndarray], n_rows: int, n_classes: int) -> tuple[str | None, np.ndarray | None]:
    preferred = ["probabilities", "predict_proba", "prob", "probs", "prob_matrix"]
    for key in data.keys():
        low = key.lower()
        if any(p in low for p in preferred) or low.startswith("prob_"):
            arr = np.asarray(data[key])
            if arr.ndim == 2 and arr.shape[0] == n_rows:
                if arr.shape[1] == n_classes:
                    return key, arr
                raise DataAlignmentError(
                    f"Probability array {key} has {arr.shape[1]} columns; expected {n_classes}"
                )
    return None, None


def _npz_oof_flag(data: Mapping[str, np.ndarray]) -> bool | None:
    for key in ("is_oof", "oof", "is_out_of_fold", "out_of_fold"):
        if key in data:
            arr = np.asarray(data[key]).reshape(-1)
            if arr.size and bool(arr[0]):
                return True
            return False
    return None


def _map_id_values(values: Sequence[Any], expected_ids: Sequence[str]) -> tuple[np.ndarray, str]:
    expected = list(expected_ids)
    expected_set = set(expected)
    lookup = {sample_id: sample_id for sample_id in expected}
    basename_lookup: dict[str, str] = {}
    basename_collision = False
    for sample_id in expected:
        base = sample_id.rsplit("/", 1)[-1]
        if base in basename_lookup and basename_lookup[base] != sample_id:
            basename_collision = True
        basename_lookup[base] = sample_id

    mapped = []
    used_path_normalization = False
    for value in values:
        if isinstance(value, (bytes, bytearray)):
            value = value.decode("utf-8", errors="replace")
        text = str(value).strip()
        if text in lookup:
            mapped.append(lookup[text])
            continue
        normalized = sample_id_from_path(text)
        if normalized in expected_set:
            mapped.append(normalized)
            used_path_normalization = True
            continue
        if not basename_collision and text in basename_lookup:
            mapped.append(basename_lookup[text])
            used_path_normalization = True
            continue
        raise DataAlignmentError(f"Sample identifier not present in expected split IDs: {text!r}")

    arr = np.asarray(mapped, dtype=object)
    if len(set(arr.tolist())) != len(arr):
        raise DataAlignmentError("Duplicate sample identifiers in prediction/feature file")
    return arr, "path_id" if used_path_normalization else "sample_id"


def _validate_true_labels_if_present(
    values: Sequence[Any] | None,
    expected_labels: np.ndarray,
    class_to_idx: Mapping[str, int],
    context: str,
) -> None:
    if values is None:
        return
    mapped = map_labels(values, class_to_idx)
    if mapped.shape[0] != expected_labels.shape[0]:
        raise DataAlignmentError(f"{context}: true-label count mismatch")
    if not np.array_equal(mapped, expected_labels):
        raise DataAlignmentError(f"{context}: embedded true labels do not match expected labels")


def _positional_alignment_allowed(
    spec: InputSpec,
    cfg: PhaseConfig,
    validated_by_true_label: bool,
) -> tuple[bool, str]:
    if validated_by_true_label and cfg.allow_positional_alignment:
        return True, "positional_true_label_validated"
    if cfg.allow_unverified_positional_alignment and spec.unverified_positional_allowed:
        return True, "positional_unverified"
    if spec.positional_allowed and cfg.allow_positional_alignment:
        return True, "positional_unverified"
    return False, "none"


def _build_prediction_frame(
    *,
    spec: InputSpec,
    split_name: str,
    expected_ids: Sequence[str],
    expected_labels: np.ndarray,
    class_to_idx: Mapping[str, int],
    raw_predictions: Sequence[Any],
    raw_ids: Sequence[Any] | None,
    raw_true_labels: Sequence[Any] | None,
    prob_columns: Sequence[str] | None,
    prob_values: np.ndarray | None,
    alignment_method: str,
    warnings: list[str],
) -> pd.DataFrame:
    n = len(expected_ids)
    pred_arr = np.asarray(list(raw_predictions), dtype=object)
    if pred_arr.shape[0] != n:
        raise DataAlignmentError(
            f"{spec.name}: prediction count {pred_arr.shape[0]} != expected {n}"
        )
    y_pred = map_labels(pred_arr, class_to_idx)
    _validate_true_labels_if_present(raw_true_labels, expected_labels, class_to_idx, spec.name)

    if prob_values is not None:
        probs = np.asarray(prob_values, dtype=np.float64)
        if probs.shape != (n, len(set(class_to_idx.values()))):
            raise DataAlignmentError(
                f"{spec.name}: probability shape {probs.shape} != {(n, len(set(class_to_idx.values())))}"
            )
        if np.isnan(probs).any() or (probs < -1e-9).any():
            raise DataAlignmentError(f"{spec.name}: probabilities contain NaN or negative values")
        row_sums = probs.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-3):
            raise DataAlignmentError(
                f"{spec.name}: probability rows do not sum to 1 (min={row_sums.min()}, max={row_sums.max()})"
            )
        probs = np.clip(probs, 0.0, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
    else:
        probs = None

    data: dict[str, Any] = {
        "sample_id": list(expected_ids),
        "true_label": expected_labels.astype(int),
        "prediction": y_pred,
    }
    if probs is not None:
        classes = sorted(set(class_to_idx.values()))
        if prob_columns:
            # prob_columns may be plain names (NPZ path) or (column, class_idx)
            # tuples (CSV path). Explicit class indices are preferred.
            if isinstance(prob_columns[0], tuple):
                for col, idx in prob_columns:
                    pos = classes.index(int(idx))
                    data[f"prob_{int(idx)}"] = probs[:, pos]
            else:
                for col, idx in zip(prob_columns, classes):
                    data[f"prob_{idx}"] = probs[:, classes.index(idx)]
        else:
            for j, idx in enumerate(classes):
                data[f"prob_{idx}"] = probs[:, j]
    frame = pd.DataFrame(data)
    if alignment_method == "positional_unverified":
        warnings.append(
            f"{spec.name}: positional alignment is unverified; no sample identifiers "
            "or matching true-label sequence were present"
        )
    return frame


def load_prediction_source(
    spec: InputSpec,
    *,
    input_roots: Sequence[Path],
    split: SplitData,
    split_name: str,
    cfg: PhaseConfig,
) -> LoadedPrediction:
    """Load one prediction file and align it to the requested split."""

    expected_ids = split.ids(split_name)
    expected_labels = split.y(split_name)
    n_classes = len(set(split.class_to_idx.values()))
    path, searched = _find_input_path(spec, input_roots)
    if path is None:
        raise FileNotFoundError(
            f"Missing prediction input '{spec.name}'. Searched:\n  "
            + "\n  ".join(str(p) for p in searched)
        )

    fmt = _file_format(path, spec.format)
    warnings: list[str] = []
    metadata: dict[str, Any] = {"searched_paths": [str(p) for p in searched]}

    if fmt == "csv":
        df = pd.read_csv(path)
        if df.empty:
            raise DataAlignmentError(f"Empty prediction CSV: {path}")
        if spec.oof_required:
            name_has_oof = "oof" in path.name.lower() or "out_of_fold" in str(path).lower()
            flag_cols = [
                c for c in df.columns
                if str(c).lower() in {"is_oof", "oof", "is_out_of_fold", "out_of_fold"}
            ]
            column_certified = bool(flag_cols) and bool(df[flag_cols[0]].iloc[0])
            if not (name_has_oof or column_certified or cfg.stacking_oof_attestation):
                raise DataAlignmentError(
                    f"{spec.name}: file is not certified as out-of-fold. "
                    "Use a filename containing 'oof' or provide is_oof metadata."
                )
            metadata["is_oof"] = True
        id_col = _column_lookup(df, spec.id_columns)
        label_col = _column_lookup(df, spec.label_columns)
        pred_col = _prediction_column(df, spec)
        prob_cols = _probability_columns_csv(df, spec, split.class_to_idx)
        prob_column_names = [col for col, _idx in prob_cols]

        if id_col is not None:
            ids, method = _map_id_values(df[id_col].tolist(), expected_ids)
            order = pd.Series(range(len(ids)), index=ids)
            if len(order) != len(set(order.index)):
                raise DataAlignmentError("Duplicate mapped sample identifiers")
            expected_pos = {sid: i for i, sid in enumerate(expected_ids)}
            positions = np.asarray([expected_pos[sid] for sid in ids], dtype=int)
            if set(ids.tolist()) != set(expected_ids):
                missing = sorted(set(expected_ids) - set(ids.tolist()))[:5]
                extra = sorted(set(ids.tolist()) - set(expected_ids))[:5]
                raise DataAlignmentError(
                    f"{spec.name}: ID set mismatch. Missing={missing}, extra={extra}"
                    if (missing or extra)
                    else f"{spec.name}: ID set mismatch"
                )
            # Reorder rows to official split order without changing labels.
            sorted_positions = np.argsort(positions, kind="stable")
            pred_values = df[pred_col].to_numpy()[sorted_positions]
            true_values = df[label_col].to_numpy()[sorted_positions] if label_col else None
            id_values = np.asarray(expected_ids, dtype=object)
            alignment_method = method
        else:
            if label_col is None:
                allowed, method = _positional_alignment_allowed(spec, cfg, False)
                if not allowed:
                    raise DataAlignmentError(
                        f"{spec.name}: no sample identifier or true-label column; "
                        "positional alignment is disabled"
                    )
                alignment_method = method
            else:
                true_values = df[label_col].to_numpy()
                _validate_true_labels_if_present(true_values, expected_labels, split.class_to_idx, spec.name)
                allowed, method = _positional_alignment_allowed(spec, cfg, True)
                if not allowed:
                    raise DataAlignmentError(f"{spec.name}: positional alignment disabled")
                alignment_method = method
            pred_values = df[pred_col].to_numpy()
            true_values = df[label_col].to_numpy() if label_col else None
            id_values = None

        prob_values = None
        if prob_cols:
            prob_values = df[prob_column_names].to_numpy(dtype=np.float64)
        frame = _build_prediction_frame(
            spec=spec,
            split_name=split_name,
            expected_ids=expected_ids,
            expected_labels=expected_labels,
            class_to_idx=split.class_to_idx,
            raw_predictions=pred_values,
            raw_ids=id_values,
            raw_true_labels=true_values,
            prob_columns=prob_cols,
            prob_values=prob_values,
            alignment_method=alignment_method,
            warnings=warnings,
        )
        metadata.update({"columns": list(df.columns), "id_column": id_col, "label_column": label_col})

    elif fmt in {"npz", "npy"}:
        if fmt == "npz":
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
        else:
            data = {"array": np.load(path, allow_pickle=False)}

        if spec.oof_required:
            flag = _npz_oof_flag(data)
            name_has_oof = "oof" in path.name.lower() or "out_of_fold" in str(path).lower()
            if flag is not True and not name_has_oof and not cfg.stacking_oof_attestation:
                raise DataAlignmentError(
                    f"{spec.name}: file is not certified as out-of-fold. "
                    "Use a filename containing 'oof' or provide is_oof metadata."
                )
            metadata["is_oof"] = True

        pred_key, pred_arr = _npz_prediction(data, spec, split_name, len(expected_ids))
        pred_arr = np.asarray(pred_arr).reshape(-1)
        id_key, id_arr = _npz_ids(data, len(expected_ids))
        label_key, label_arr = _npz_labels(data, len(expected_ids))
        prob_key, prob_arr = _npz_probabilities(data, len(expected_ids), n_classes)
        metadata.update({"prediction_key": pred_key, "id_key": id_key, "label_key": label_key, "probability_key": prob_key})

        if id_arr is not None:
            ids, method = _map_id_values(id_arr.tolist(), expected_ids)
            expected_pos = {sid: i for i, sid in enumerate(expected_ids)}
            positions = np.asarray([expected_pos[sid] for sid in ids], dtype=int)
            if set(ids.tolist()) != set(expected_ids):
                raise DataAlignmentError(f"{spec.name}: ID set mismatch")
            sorted_positions = np.argsort(positions, kind="stable")
            pred_values = pred_arr[sorted_positions]
            true_values = label_arr[sorted_positions] if label_arr is not None else None
            alignment_method = method
        else:
            if label_arr is not None:
                _validate_true_labels_if_present(label_arr, expected_labels, split.class_to_idx, spec.name)
                allowed, method = _positional_alignment_allowed(spec, cfg, True)
            else:
                allowed, method = _positional_alignment_allowed(spec, cfg, False)
            if not allowed:
                raise DataAlignmentError(
                    f"{spec.name}: array has no IDs/labels and positional alignment is disabled"
                )
            pred_values = pred_arr
            true_values = label_arr
            alignment_method = method

        frame = _build_prediction_frame(
            spec=spec,
            split_name=split_name,
            expected_ids=expected_ids,
            expected_labels=expected_labels,
            class_to_idx=split.class_to_idx,
            raw_predictions=pred_values,
            raw_ids=None,
            raw_true_labels=true_values,
            prob_columns=None,
            prob_values=prob_arr,
            alignment_method=alignment_method,
            warnings=warnings,
        )
    else:
        raise DataAlignmentError(f"Unsupported prediction format: {fmt}")

    has_probs = any(str(c).startswith("prob_") for c in frame.columns)
    return LoadedPrediction(
        model_name=spec.name,
        split_name=split_name,
        path=path,
        file_format=fmt,
        frame=frame,
        alignment_method=alignment_method,
        has_probabilities=has_probs,
        warnings=warnings,
        metadata=metadata,
    )


def load_feature_source(
    spec: InputSpec,
    *,
    input_roots: Sequence[Path],
    split: SplitData,
    split_name: str,
    cfg: PhaseConfig,
) -> LoadedFeature:
    expected_ids = split.ids(split_name)
    n_rows = len(expected_ids)
    path, searched = _find_input_path(spec, input_roots)
    if path is None:
        raise FileNotFoundError(
            f"Missing feature input '{spec.name}'. Searched:\n  "
            + "\n  ".join(str(p) for p in searched)
        )
    fmt = _file_format(path, spec.format)
    warnings: list[str] = []
    metadata: dict[str, Any] = {"searched_paths": [str(p) for p in searched]}

    if fmt == "csv":
        df = pd.read_csv(path)
        if df.empty:
            raise DataAlignmentError(f"Empty feature CSV: {path}")
        id_col = _column_lookup(df, spec.id_columns)
        feature_cols = [c for c in df.columns if c != id_col]
        matrix = df[feature_cols].to_numpy(dtype=np.float32)
        id_values = df[id_col].tolist() if id_col else None
    elif fmt == "npy":
        matrix = np.load(path, allow_pickle=False)
        id_values = None
    elif fmt == "npz":
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        matrix = None
        matrix_key = None
        preferred = ["X_val", "x_val", "features", "feature", "embeddings", "embedding", "X", "x"]
        for pref in preferred:
            for key in data.keys():
                if pref.lower() in key.lower():
                    arr = np.asarray(data[key])
                    if arr.ndim == 2 and arr.shape[0] == n_rows:
                        matrix, matrix_key = arr, key
                        break
            if matrix is not None:
                break
        if matrix is None:
            for key, arr in data.items():
                arr = np.asarray(arr)
                if arr.ndim == 2 and arr.shape[0] == n_rows:
                    matrix, matrix_key = arr, key
                    break
        if matrix is None:
            raise DataAlignmentError(f"No 2D feature array with {n_rows} rows in {path}; keys={list(data.keys())}")
        metadata["feature_key"] = matrix_key
        id_key, id_arr = _npz_ids(data, n_rows)
        id_values = id_arr.tolist() if id_arr is not None else None
        metadata["id_key"] = id_key
    else:
        raise DataAlignmentError(f"Unsupported feature format: {fmt}")

    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise DataAlignmentError(f"Feature matrix must be 2D; got {matrix.shape}")
    if matrix.shape[0] != n_rows:
        raise DataAlignmentError(f"Feature rows {matrix.shape[0]} != expected {n_rows}")
    if matrix.shape[1] == 0:
        raise DataAlignmentError("Feature matrix has zero columns")
    if np.issubdtype(matrix.dtype, np.number) and not np.isfinite(matrix).all():
        raise DataAlignmentError("Feature matrix contains NaN or infinite values")

    if id_values is not None:
        ids, method = _map_id_values(id_values, expected_ids)
        expected_pos = {sid: i for i, sid in enumerate(expected_ids)}
        positions = np.asarray([expected_pos[sid] for sid in ids], dtype=int)
        if set(ids.tolist()) != set(expected_ids):
            raise DataAlignmentError(f"{spec.name}: feature ID set mismatch")
        order = np.argsort(positions, kind="stable")
        matrix = matrix[order]
        sample_ids = np.asarray(expected_ids, dtype=object)
        alignment_method = method
    else:
        allowed, method = _positional_alignment_allowed(spec, cfg, False)
        if not allowed:
            raise DataAlignmentError(
                f"{spec.name}: feature file has no IDs and positional alignment is disabled"
            )
        sample_ids = np.asarray(expected_ids, dtype=object)
        alignment_method = method
        warnings.append(
            f"{spec.name}: positional feature alignment is unverified; no sample IDs were present"
        )

    return LoadedFeature(
        model_name=spec.name,
        split_name=split_name,
        path=path,
        file_format=fmt,
        matrix=np.asarray(matrix, dtype=np.float32),
        sample_ids=sample_ids,
        alignment_method=alignment_method,
        warnings=warnings,
        metadata=metadata,
    )


def load_prediction_specs(
    specs: Mapping[str, InputSpec],
    *,
    input_roots: Sequence[Path],
    split: SplitData,
    split_name: str,
    cfg: PhaseConfig,
) -> tuple[dict[str, LoadedPrediction], list[dict[str, Any]]]:
    loaded: dict[str, LoadedPrediction] = {}
    missing: list[dict[str, Any]] = []
    for name, spec in specs.items():
        try:
            loaded[name] = load_prediction_source(
                spec,
                input_roots=input_roots,
                split=split,
                split_name=split_name,
                cfg=cfg,
            )
        except FileNotFoundError as exc:
            missing.append({"name": name, "kind": spec.kind, "error": str(exc), "expected": spec.expected})
        except Exception as exc:
            missing.append({"name": name, "kind": spec.kind, "error": f"{type(exc).__name__}: {exc}", "expected": spec.expected})
    return loaded, missing


def load_feature_specs(
    specs: Mapping[str, InputSpec],
    *,
    input_roots: Sequence[Path],
    split: SplitData,
    split_name: str,
    cfg: PhaseConfig,
) -> tuple[dict[str, LoadedFeature], list[dict[str, Any]]]:
    loaded: dict[str, LoadedFeature] = {}
    missing: list[dict[str, Any]] = []
    for name, spec in specs.items():
        try:
            loaded[name] = load_feature_source(
                spec,
                input_roots=input_roots,
                split=split,
                split_name=split_name,
                cfg=cfg,
            )
        except FileNotFoundError as exc:
            missing.append({"name": name, "kind": spec.kind, "error": str(exc), "expected": spec.expected})
        except Exception as exc:
            missing.append({"name": name, "kind": spec.kind, "error": f"{type(exc).__name__}: {exc}", "expected": spec.expected})
    return loaded, missing
