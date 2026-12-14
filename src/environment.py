"""Environment detection and path resolution for Colab, Kaggle, and local runs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Iterable, Sequence

from config.config import PhaseConfig, repo_root_from_file


KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
COLAB_GDRIVE = Path("/content/gdrive")
COLAB_DRIVE = Path("/content/drive")


@dataclass(frozen=True)
class ResolvedPaths:
    environment: str
    repo_root: Path
    phase_root: Path
    data_root: Path | None
    dataset_dir: Path | None
    results_root: Path
    output_dir: Path
    split_path: Path | None
    labels_path: Path | None
    input_roots: tuple[Path, ...]


def detect_environment() -> str:
    if Path("/kaggle/input").is_dir() or Path("/kaggle/working").is_dir():
        return "kaggle"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except Exception:
        pass
    if COLAB_DRIVE.exists() or COLAB_GDRIVE.exists():
        return "colab"
    return "local"


def mount_google_drive(mount_point: str | Path = "/content/gdrive", force: bool = False) -> Path:
    """Mount Google Drive in Colab without assuming /content/drive is free."""

    target = Path(mount_point)
    if target.exists() and any(target.iterdir()):
        return target

    try:
        from google.colab import drive
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("google.colab is not available; not running in Colab") from exc

    if target.exists() and not force:
        return target

    drive.mount(str(target))
    if not target.exists():
        raise RuntimeError(f"Google Drive mount point was not created: {target}")
    return target


def _is_repo_root(candidate: Path) -> bool:
    return (candidate / "Phase_5_6" / "src").is_dir() or (
        candidate / "data" / "splits"
    ).is_dir()


def _is_phase_root(candidate: Path) -> bool:
    return (candidate / "src" / "environment.py").is_file() and (
        candidate / "config" / "config.py"
    ).is_file()


def find_repo_root(start: str | Path | None = None) -> Path:
    """Locate the repository root from cwd, a notebook, or this file."""

    candidates: list[Path] = []
    if start is not None:
        candidates.append(Path(start).resolve())
    candidates.extend(Path.cwd().resolve().parents)
    candidates.append(Path.cwd().resolve())
    candidates.append(repo_root_from_file())

    seen = set()
    for candidate in candidates:
        for base in (candidate, *candidate.parents):
            if base in seen:
                continue
            seen.add(base)
            if _is_repo_root(base):
                return base
            if _is_phase_root(base):
                # Phase_5_6/ layout: the project root is the parent. Flattened
                # layout: prefer a parent that looks like the data project,
                # otherwise the code root itself is the repository root.
                parent = base.parent
                if base.name == "Phase_5_6" or (parent / "data" / "splits").is_dir():
                    return parent
                return base
    raise FileNotFoundError(
        "Could not locate the project repository root. Set PhaseConfig.repo_root "
        "to the folder containing data/splits/ (and results/ if used)."
    )


def _dedupe(paths: Iterable[Path]) -> tuple[Path, ...]:
    result = []
    seen = set()
    for path in paths:
        try:
            resolved = path.resolve()
        except Exception:
            resolved = path
        if resolved not in seen:
            seen.add(resolved)
            result.append(path)
    return tuple(result)


def _candidate_split_paths(repo_root: Path) -> list[Path]:
    paths = [
        repo_root / "data" / "splits" / "split_70_15_15_seed42.json",
        repo_root / "data" / "splits" / "splits.json",
    ]
    splits_dir = repo_root / "data" / "splits"
    if splits_dir.is_dir():
        paths.extend(sorted(splits_dir.glob("*.json")))

    # Kaggle attached datasets are the only external location searched by
    # default; Drive is handled through an explicit DATA_ROOT/PROJECT_ROOT.
    if KAGGLE_INPUT.is_dir():
        paths.extend(sorted(KAGGLE_INPUT.rglob("split_70_15_15_seed42.json")))
        paths.extend(sorted(KAGGLE_INPUT.rglob("splits.json")))

    # Colab project copies commonly live under My Drive project folders.
    for drive_root in (COLAB_GDRIVE / "MyDrive", COLAB_DRIVE / "MyDrive"):
        if drive_root.is_dir():
            for project in drive_root.glob("DatePalm-Recognition-Research*"):
                paths.append(project / "data" / "splits" / "split_70_15_15_seed42.json")
                paths.append(project / "data" / "splits" / "splits.json")
    return paths


def _find_existing(paths: Sequence[Path]) -> Path | None:
    for path in paths:
        if path.is_file():
            return path
    return None


def _candidate_dataset_roots(
    data_root: Path | None,
    repo_root: Path,
    explicit_dataset_dir: Path | None,
) -> list[Path]:
    roots: list[Path] = []
    if explicit_dataset_dir is not None:
        roots.append(explicit_dataset_dir)
    if data_root is not None:
        roots.append(data_root)
        roots.append(data_root / "dataset_clean")
        roots.append(data_root / "data" / "processed" / "dataset_clean")
    roots.extend(
        [
            repo_root / "data" / "processed" / "dataset_clean",
            repo_root / "data",
            KAGGLE_INPUT,
        ]
    )
    for drive_root in (COLAB_GDRIVE / "MyDrive", COLAB_DRIVE / "MyDrive"):
        if drive_root.is_dir():
            for project in drive_root.glob("DatePalm-Recognition-Research*"):
                roots.append(project / "data" / "processed" / "dataset_clean")
                roots.append(project / "data")
    return roots


def discover_dataset_dir(
    data_root: Path | None,
    repo_root: Path,
    class_names: Sequence[str] | None = None,
    explicit_dataset_dir: Path | None = None,
    max_depth: int = 7,
) -> Path | None:
    """Find the directory that directly contains the class folders.

    If class_names are supplied, a candidate must contain every class folder.
    If no class names are available, the first plausible image dataset root is
    returned only when it is explicitly configured.
    """

    roots = _candidate_dataset_roots(data_root, repo_root, explicit_dataset_dir)
    wanted = set(class_names or [])

    for root in roots:
        if not root.is_dir():
            continue
        if explicit_dataset_dir is not None and root == explicit_dataset_dir:
            return root
        if wanted:
            if all((root / name).is_dir() for name in wanted):
                return root
            # A Kaggle input slug may nest the clean dataset one or more
            # levels below /kaggle/input.
            if root in (KAGGLE_INPUT,) or "kaggle" in str(root).lower():
                for current, dirs, _files in os.walk(root):
                    depth = len(Path(current).relative_to(root).parts)
                    if depth > max_depth:
                        dirs[:] = []
                        continue
                    if all((Path(current) / name).is_dir() for name in wanted):
                        return Path(current)
        else:
            # Without class names we only trust an explicitly supplied root.
            if explicit_dataset_dir is not None and root == explicit_dataset_dir:
                return root
    return None


def resolve_paths(cfg: PhaseConfig, start: str | Path | None = None) -> ResolvedPaths:
    """Resolve all configurable paths for the current execution environment."""

    environment = cfg.environment if cfg.environment != "auto" else detect_environment()
    repo_root = Path(cfg.repo_root).resolve() if cfg.repo_root else find_repo_root(start)
    code_root = repo_root_from_file()
    if cfg.phase_root:
        phase_root = Path(cfg.phase_root).resolve()
    elif (repo_root / "Phase_5_6" / "src" / "environment.py").is_file():
        phase_root = repo_root / "Phase_5_6"
    elif (repo_root / "src" / "environment.py").is_file():
        phase_root = repo_root
    else:
        phase_root = code_root

    env_data_root = os.environ.get("DATEPALM_DATA_ROOT") or os.environ.get("DATA_ROOT")
    data_root = Path(cfg.data_root or env_data_root).resolve() if (cfg.data_root or env_data_root) else None
    dataset_dir = Path(cfg.dataset_dir).resolve() if cfg.dataset_dir else None
    results_root = Path(cfg.results_root).resolve() if cfg.results_root else repo_root / "results"
    output_dir = (
        Path(cfg.output_dir).resolve()
        if cfg.output_dir
        else phase_root / "outputs"
    )

    split_candidates = [_find_existing(_candidate_split_paths(repo_root))]
    explicit_split = Path(cfg.split_path).resolve() if cfg.split_path else None
    split_path = explicit_split if explicit_split and explicit_split.is_file() else split_candidates[0]

    labels_candidates = []
    if cfg.labels_path:
        labels_candidates.append(Path(cfg.labels_path))
    if results_root.is_dir():
        labels_candidates.extend(
            [
                results_root / "metrics" / "val_labels.npy",
                results_root / "val_labels.npy",
            ]
        )
        labels_candidates.extend(sorted(results_root.rglob("val_labels.npy")))
    labels_path = _find_existing(labels_candidates)

    input_root_candidates = [
        results_root,
        repo_root,
        phase_root,
    ]
    if data_root is not None:
        input_root_candidates.append(data_root)
    if KAGGLE_INPUT.is_dir():
        input_root_candidates.append(KAGGLE_INPUT)
    input_roots = _dedupe(input_root_candidates)

    return ResolvedPaths(
        environment=environment,
        repo_root=repo_root,
        phase_root=phase_root,
        data_root=data_root,
        dataset_dir=dataset_dir,
        results_root=results_root,
        output_dir=output_dir,
        split_path=split_path,
        labels_path=labels_path,
        input_roots=input_roots,
    )


def prepare_output_dir(path: str | Path) -> Path:
    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def describe_paths(paths: ResolvedPaths) -> str:
    lines = [
        f"environment={paths.environment}",
        f"repo_root={paths.repo_root}",
        f"phase_root={paths.phase_root}",
        f"data_root={paths.data_root}",
        f"dataset_dir={paths.dataset_dir}",
        f"results_root={paths.results_root}",
        f"output_dir={paths.output_dir}",
        f"split_path={paths.split_path}",
        f"labels_path={paths.labels_path}",
    ]
    return "\n".join(lines)
