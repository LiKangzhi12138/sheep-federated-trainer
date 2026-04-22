from __future__ import annotations

import json
import re
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class PathManager:
    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parent.parent

        self.models_dir = self.root_dir / "models"
        self.base_model_dir = self.models_dir / "base"
        self.trained_model_dir = self.models_dir / "trained"

        self.datasets_dir = self.root_dir / "datasets"
        self.raw_dataset_dir = self.datasets_dir / "sheep_raw"
        self.raw_test_dir = self.raw_dataset_dir / "test"
        self.raw_valid_dir = self.raw_dataset_dir / "valid"

        self.standard_yolov8_dataset_dir = (
            self.raw_dataset_dir / "aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8"
        )
        self.standard_yolov8_train_images_dir = self.standard_yolov8_dataset_dir / "train" / "images"
        self.standard_yolov8_train_labels_dir = self.standard_yolov8_dataset_dir / "train" / "labels"
        self.standard_yolov8_data_yaml = self.standard_yolov8_dataset_dir / "data.yaml"

        self.client_a_dir = self.datasets_dir / "sheep_client_a"
        self.client_b_dir = self.datasets_dir / "sheep_client_b"

        self.custom_split_dir = self.datasets_dir / "custom_split"
        self.custom_split_client_a_dir = self.custom_split_dir / "client_a"
        self.custom_split_client_b_dir = self.custom_split_dir / "client_b"
        self.custom_split_shared_val_dir = self.custom_split_dir / "shared_val"

        self.runs_dir = self.root_dir / "runs"
        self.logs_dir = self.root_dir / "logs"
        self.exports_dir = self.root_dir / "exports"
        self.tools_dir = self.root_dir / "tools"

        self.training_history_file = self.logs_dir / "training_history.json"
        self.dataset_split_log_file = self.logs_dir / "dataset_split_log.txt"
        self.custom_split_log_file = self.logs_dir / "custom_split_log.txt"
        self.custom_split_report_file = self.custom_split_dir / "split_report.json"

        self.default_base_model_path = self.base_model_dir / "yolov8n.pt"
        self.default_client_a_yaml = self.client_a_dir / "data.yaml"
        self.default_client_b_yaml = self.client_b_dir / "data.yaml"
        self.default_custom_client_a_yaml = self.custom_split_client_a_dir / "data.yaml"
        self.default_custom_client_b_yaml = self.custom_split_client_b_dir / "data.yaml"

    def required_directories(self) -> list[tuple[str, Path, str]]:
        return [
            ("项目根目录", self.root_dir, "整个工具的固定根目录"),
            ("基础模型目录", self.base_model_dir, "放置 YOLO 基础模型，例如 yolov8n.pt"),
            ("训练后模型输出目录", self.trained_model_dir, "保存客户端 A/B 最终导出的模型"),
            ("原始数据总目录", self.raw_dataset_dir, "原始绵羊数据总目录"),
            ("原始 test 目录", self.raw_test_dir, "放置 sheep_raw\\test 下的图片和标签"),
            ("原始 valid 目录", self.raw_valid_dir, "放置 sheep_raw\\valid 下的图片和标签"),
            (
                "标准 YOLOv8 数据集目录",
                self.standard_yolov8_dataset_dir,
                "放置已下载的 aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8 数据集",
            ),
            (
                "标准 YOLOv8 train/images",
                self.standard_yolov8_train_images_dir,
                "新的 500/500/208 自定义切分会从这里读取原始训练图片",
            ),
            (
                "标准 YOLOv8 train/labels",
                self.standard_yolov8_train_labels_dir,
                "新的 500/500/208 自定义切分会从这里读取原始训练标签",
            ),
            ("客户端 A 数据目录", self.client_a_dir, "保存旧规则下客户端 A 的 train/val/test 数据和 data.yaml"),
            ("客户端 B 数据目录", self.client_b_dir, "保存旧规则下客户端 B 的 train/val/test 数据和 data.yaml"),
            ("自定义切分输出目录", self.custom_split_dir, "保存 500/500/208 新规则下的标准化数据"),
            (
                "自定义切分 Client A",
                self.custom_split_client_a_dir,
                "保存 client_a/train、client_a/test 和 client_a/data.yaml",
            ),
            (
                "自定义切分 Client B",
                self.custom_split_client_b_dir,
                "保存 client_b/train、client_b/test 和 client_b/data.yaml",
            ),
            (
                "自定义共享验证集",
                self.custom_split_shared_val_dir,
                "保存 shared_val/images 和 shared_val/labels",
            ),
            ("训练运行目录", self.runs_dir, "Ultralytics 训练过程输出目录"),
            ("日志目录", self.logs_dir, "保存错误日志、数据切分日志和训练历史"),
            ("导出目录", self.exports_dir, "预留给后续导出或联邦测试辅助文件"),
            ("工具脚本目录", self.tools_dir, "保存 Streamlit 页面和辅助脚本"),
        ]

    def ensure_project_structure(self) -> list[Path]:
        created_paths: list[Path] = []
        for _, directory, _ in self.required_directories():
            if not directory.exists():
                directory.mkdir(parents=True, exist_ok=True)
                created_paths.append(directory)

        if not self.training_history_file.exists():
            self.write_json(self.training_history_file, [])
        if not self.dataset_split_log_file.exists():
            self.append_text_log(self.dataset_split_log_file, "")
        if not self.custom_split_log_file.exists():
            self.append_text_log(self.custom_split_log_file, "")

        return created_paths

    def directory_status_rows(self) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for label, directory, purpose in self.required_directories():
            rows.append(
                {
                    "名称": label,
                    "绝对路径": str(directory),
                    "是否存在": "是" if directory.exists() else "否",
                    "用途说明": purpose,
                }
            )
        return rows

    def list_base_models(self) -> list[str]:
        if not self.base_model_dir.exists():
            return []
        return sorted(path.name for path in self.base_model_dir.glob("*.pt"))

    def resolve_model_path(self, selected_model_name: str | None, manual_model_path: str | None) -> Path:
        manual_model_path = (manual_model_path or "").strip()
        if manual_model_path:
            return Path(manual_model_path).expanduser().resolve()

        model_name = (selected_model_name or "").strip()
        if not model_name:
            return self.default_base_model_path.resolve()
        return (self.base_model_dir / model_name).resolve()

    def resolve_path(self, raw_path: str | Path | None, fallback: Path) -> Path:
        if raw_path is None:
            return fallback.resolve()
        raw_str = str(raw_path).strip()
        if not raw_str:
            return fallback.resolve()
        return Path(raw_str).expanduser().resolve()

    def build_training_job_file(self, client_key: str) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return self.logs_dir / f"job_{client_key}_{timestamp}.json"

    def build_training_result_file(self, client_key: str) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return self.logs_dir / f"result_{client_key}_{timestamp}.json"

    def write_json(self, file_path: str | Path, data: Any) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    def read_json(self, file_path: str | Path, default: Any) -> Any:
        path = Path(file_path)
        if not path.exists():
            return default
        try:
            with path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError:
            return default

    def append_text_log(self, file_path: str | Path, text: str) -> Path:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(text)
        return path

    def write_error_log(self, title: str, exception: Exception | BaseException, extra: str | None = None) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = self.logs_dir / f"error_{timestamp}.log"

        trace_text = traceback.format_exc()
        if not trace_text.strip() or trace_text.strip() == "NoneType: None":
            trace_text = "".join(
                traceback.format_exception(type(exception), exception, exception.__traceback__)
            )

        with log_path.open("w", encoding="utf-8") as file:
            file.write(f"[{timestamp}] {title}\n")
            if extra:
                file.write(f"{extra}\n\n")
            file.write(trace_text)
        return log_path

    def sanitize_model_filename(self, file_name: str, fallback: str) -> str:
        candidate = (file_name or "").strip()
        if not candidate:
            candidate = fallback
        candidate = re.sub(r'[<>:"/\\\\|?*]+', "_", candidate)
        if not candidate.lower().endswith(".pt"):
            candidate = f"{candidate}.pt"
        return candidate

    def to_yaml_path(self, path: Path) -> str:
        return path.resolve().as_posix()
