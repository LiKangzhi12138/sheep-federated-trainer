from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from path_manager import PathManager


RESULT_IMAGE_NAMES = [
    "results.png",
    "confusion_matrix.png",
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
]


def collect_result_artifacts(output_dir: str | Path | None) -> dict[str, Any]:
    if not output_dir:
        return {
            "output_dir": "",
            "best_pt": "",
            "last_pt": "",
            "results_csv": "",
            "images": {name: "" for name in RESULT_IMAGE_NAMES},
        }

    run_dir = Path(output_dir).resolve()
    weights_dir = run_dir / "weights"

    images = {name: str((run_dir / name).resolve()) if (run_dir / name).exists() else "" for name in RESULT_IMAGE_NAMES}

    return {
        "output_dir": str(run_dir),
        "best_pt": str((weights_dir / "best.pt").resolve()) if (weights_dir / "best.pt").exists() else "",
        "last_pt": str((weights_dir / "last.pt").resolve()) if (weights_dir / "last.pt").exists() else "",
        "results_csv": str((run_dir / "results.csv").resolve()) if (run_dir / "results.csv").exists() else "",
        "images": images,
    }


def append_training_history(record: dict[str, Any], history_file: str | Path | None = None) -> None:
    path_manager = PathManager()
    history_path = Path(history_file).resolve() if history_file else path_manager.training_history_file
    history_path.parent.mkdir(parents=True, exist_ok=True)

    current = load_training_history(history_path)
    current.insert(0, record)
    path_manager.write_json(history_path, current[:50])


def load_training_history(history_file: str | Path | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    path_manager = PathManager()
    history_path = Path(history_file).resolve() if history_file else path_manager.training_history_file
    records = path_manager.read_json(history_path, [])
    if not isinstance(records, list):
        return []
    return records[:limit] if limit else records


def discover_training_runs(runs_dir: str | Path | None = None, limit: int = 10) -> list[dict[str, str]]:
    path_manager = PathManager()
    base_dir = Path(runs_dir).resolve() if runs_dir else path_manager.runs_dir
    if not base_dir.exists():
        return []

    discovered: list[dict[str, str]] = []
    for results_csv in base_dir.rglob("results.csv"):
        run_dir = results_csv.parent
        artifacts = collect_result_artifacts(run_dir)
        discovered.append(
            {
                "task_name": run_dir.name,
                "output_dir": str(run_dir),
                "success": "是" if artifacts["best_pt"] else "否",
                "best_pt_exists": "是" if artifacts["best_pt"] else "否",
                "created_at": datetime.fromtimestamp(run_dir.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    discovered.sort(key=lambda item: item["created_at"], reverse=True)
    return discovered[:limit]
