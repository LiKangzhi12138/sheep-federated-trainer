from __future__ import annotations

import hashlib
import random
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from path_manager import IMAGE_EXTENSIONS, PathManager


EXPECTED_TOTAL_SAMPLES = 524
TRAIN_POOL_SIZE = 400
TEST_POOL_SIZE = 124
CLIENT_TRAIN_SIZE = 200
CLIENT_TEST_SIZE = 62
SOURCE_DIR_NAMES = ("test", "valid")
PAIR_MARKER_DIRS = {
    "images",
    "image",
    "imgs",
    "labels",
    "label",
    "annotations",
    "annotation",
    "ann",
    "anns",
}


class DatasetSplitError(Exception):
    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        log_path: str | None = None,
    ) -> None:
        super().__init__(message)
        self.details = details or {}
        self.log_path = log_path


@dataclass
class PairedSample:
    source_name: str
    image_path: Path
    label_path: Path
    image_relative_path: str
    label_relative_path: str
    output_relative_image_path: str
    output_relative_label_path: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_name": self.source_name,
            "image_path": str(self.image_path),
            "label_path": str(self.label_path),
            "image_relative_path": self.image_relative_path,
            "label_relative_path": self.label_relative_path,
            "output_relative_image_path": self.output_relative_image_path,
            "output_relative_label_path": self.output_relative_label_path,
        }


@dataclass
class DatasetScanSummary:
    raw_dir: str
    source_directories: dict[str, str]
    total_images: int
    total_labels: int
    total_pairs: int
    source_image_counts: dict[str, int]
    source_label_counts: dict[str, int]
    missing_labels: list[str] = field(default_factory=list)
    missing_images: list[str] = field(default_factory=list)
    invalid_label_files: list[str] = field(default_factory=list)
    ambiguous_matches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    paired_samples: list[PairedSample] = field(default_factory=list)

    def to_dict(self, include_samples: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if include_samples:
            data["paired_samples"] = [sample.to_dict() for sample in self.paired_samples]
        else:
            data.pop("paired_samples", None)
        return data


@dataclass
class DatasetSplitResult:
    raw_dir: str
    client_a_dir: str
    client_b_dir: str
    total_images_scanned: int
    total_labels_scanned: int
    total_pairs: int
    selected_total_samples: int
    training_pool_count: int
    testing_pool_count: int
    client_a_train_count: int
    client_a_val_count: int
    client_a_test_count: int
    client_b_train_count: int
    client_b_val_count: int
    client_b_test_count: int
    client_a_yaml: str
    client_b_yaml: str
    class_names: list[str]
    default_class_names_used: bool
    class_names_message: str
    source_image_counts: dict[str, int]
    source_label_counts: dict[str, int]
    missing_labels: list[str]
    missing_images: list[str]
    invalid_label_files: list[str]
    ambiguous_matches: list[str]
    warnings: list[str]
    log_file: str
    seed: int
    can_train: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_class_names(raw_text: str | None, *, default_if_empty: bool = True) -> list[str]:
    candidate = (raw_text or "").replace("，", ",").replace("\n", ",")
    names = [item.strip() for item in candidate.split(",") if item.strip()]
    if names:
        return names
    return ["sheep"] if default_if_empty else []


def load_class_names_from_raw_dataset(raw_dir: Path) -> list[str] | None:
    candidate_files: list[Path] = []
    for base_dir in [raw_dir, raw_dir / "test", raw_dir / "valid"]:
        candidate_files.extend(
            [
                base_dir / "data.yaml",
                base_dir / "dataset.yaml",
                base_dir / "data.yml",
                base_dir / "dataset.yml",
            ]
        )

    for yaml_path in candidate_files:
        if not yaml_path.exists():
            continue
        try:
            with yaml_path.open("r", encoding="utf-8") as file:
                content = yaml.safe_load(file) or {}
            names = content.get("names")
            if isinstance(names, list) and names:
                return [str(item) for item in names]
            if isinstance(names, dict) and names:
                ordered_keys = sorted(
                    names.keys(),
                    key=lambda item: int(item) if str(item).isdigit() else str(item),
                )
                return [str(names[key]) for key in ordered_keys]
        except Exception:
            continue
    return None


def resolve_class_names(raw_dir: Path, manual_class_names_text: str | None = None) -> tuple[list[str], bool, str]:
    manual_names = parse_class_names(manual_class_names_text, default_if_empty=False)
    if manual_names:
        return manual_names, False, f"已使用手动填写的类别名称：{', '.join(manual_names)}"

    detected_names = load_class_names_from_raw_dataset(raw_dir)
    if detected_names:
        return detected_names, False, f"已自动检测到类别名称：{', '.join(detected_names)}"

    return ["sheep"], True, "未检测到明确类别定义，已默认使用 sheep 单类别。"


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def summarize_dataset_yaml(data_yaml_path: str | Path) -> dict[str, Any]:
    yaml_path = Path(data_yaml_path).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml 文件不存在：{yaml_path}")

    try:
        with yaml_path.open("r", encoding="utf-8") as file:
            content = yaml.safe_load(file) or {}
    except Exception as exception:
        raise RuntimeError(f"读取 data.yaml 失败：{yaml_path}。原因：{exception}") from exception

    base_path_value = content.get("path")
    base_path = Path(base_path_value).resolve() if base_path_value else yaml_path.parent.resolve()
    train_dir = (base_path / content.get("train", "")).resolve()
    val_dir = (base_path / content.get("val", "")).resolve()
    test_dir = (
        (base_path / content.get("test", "")).resolve()
        if content.get("test")
        else (base_path / "images" / "test").resolve()
    )

    return {
        "base_path": str(base_path),
        "train_dir": str(train_dir),
        "val_dir": str(val_dir),
        "test_dir": str(test_dir),
        "train_count": count_images(train_dir),
        "val_count": count_images(val_dir),
        "test_count": count_images(test_dir),
    }


def _normalize_relative_key(relative_path: Path) -> str:
    return relative_path.with_suffix("").as_posix().lower()


def _clean_relative_key(relative_path: Path) -> str:
    parts = [part.lower() for part in relative_path.with_suffix("").parts if part.lower() not in PAIR_MARKER_DIRS]
    if not parts:
        return relative_path.stem.lower()
    return "/".join(parts)


def _clean_relative_path_for_output(relative_path: Path) -> Path:
    parts = [part for part in relative_path.parts if part.lower() not in PAIR_MARKER_DIRS]
    if not parts:
        return Path(relative_path.name)
    return Path(*parts)


def _build_output_relative_path(
    source_name: str,
    image_relative_path: Path,
    used_output_paths: set[str],
) -> Path:
    base_relative_path = _clean_relative_path_for_output(image_relative_path)
    candidate = Path(source_name) / base_relative_path
    if not candidate.suffix:
        candidate = candidate.with_suffix(image_relative_path.suffix.lower())

    key = candidate.as_posix().lower()
    if key not in used_output_paths:
        used_output_paths.add(key)
        return candidate

    hash_prefix = hashlib.md5(
        f"{source_name}:{image_relative_path.as_posix()}".encode("utf-8")
    ).hexdigest()[:8]
    candidate = candidate.with_name(f"{candidate.stem}_{hash_prefix}{candidate.suffix}")

    key = candidate.as_posix().lower()
    counter = 1
    while key in used_output_paths:
        candidate = candidate.with_name(f"{candidate.stem}_{counter}{candidate.suffix}")
        key = candidate.as_posix().lower()
        counter += 1

    used_output_paths.add(key)
    return candidate


def _validate_yolo_label(label_path: Path) -> str | None:
    try:
        content = label_path.read_text(encoding="utf-8-sig")
    except Exception as exception:
        return f"标签文件读取失败：{exception}"

    for line_number, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            return f"第 {line_number} 行字段数量不足 5 个，无法识别为 YOLO 检测标签。"
        try:
            for value in parts:
                float(value)
        except ValueError:
            return f"第 {line_number} 行包含非数字内容，无法识别为 YOLO 检测标签。"
    return None


def _discover_source_directories(raw_dir: Path) -> dict[str, Path]:
    source_directories: dict[str, Path] = {}
    missing_directories: list[str] = []

    for source_name in SOURCE_DIR_NAMES:
        source_dir = raw_dir / source_name
        if source_dir.exists() and source_dir.is_dir():
            source_directories[source_name] = source_dir
        else:
            missing_directories.append(source_name)

    if missing_directories:
        missing_text = "、".join(missing_directories)
        raise DatasetSplitError(
            f"原始数据目录下缺少以下子目录：{missing_text}。当前自动切分模式要求存在 sheep_raw\\test 和 sheep_raw\\valid。"
        )

    return source_directories


def _scan_source_directory(
    source_name: str,
    source_dir: Path,
    used_output_paths: set[str],
) -> tuple[int, int, list[PairedSample], list[str], list[str], list[str], list[str]]:
    image_paths = sorted(
        path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    label_paths = sorted(path for path in source_dir.rglob("*.txt") if path.is_file())

    label_exact_index: dict[str, list[Path]] = defaultdict(list)
    label_clean_index: dict[str, list[Path]] = defaultdict(list)
    label_name_index: dict[str, list[Path]] = defaultdict(list)

    for label_path in label_paths:
        relative_label_path = label_path.relative_to(source_dir)
        label_exact_index[_normalize_relative_key(relative_label_path)].append(label_path)
        label_clean_index[_clean_relative_key(relative_label_path)].append(label_path)
        label_name_index[label_path.stem.lower()].append(label_path)

    consumed_labels: set[Path] = set()
    reserved_ambiguous_labels: set[Path] = set()
    paired_samples: list[PairedSample] = []
    missing_labels: list[str] = []
    invalid_label_files: list[str] = []
    ambiguous_matches: list[str] = []

    for image_path in image_paths:
        relative_image_path = image_path.relative_to(source_dir)
        lookup_candidates = [
            ("相对路径", _normalize_relative_key(relative_image_path), label_exact_index),
            ("规范化路径", _clean_relative_key(relative_image_path), label_clean_index),
            ("文件名", image_path.stem.lower(), label_name_index),
        ]

        matched_label: Path | None = None
        ambiguity_message = ""
        reserved_for_this_image: list[Path] = []

        for match_type, lookup_key, lookup_index in lookup_candidates:
            candidates = [
                candidate for candidate in lookup_index.get(lookup_key, []) if candidate not in consumed_labels
            ]
            if len(candidates) == 1:
                matched_label = candidates[0]
                break
            if len(candidates) > 1:
                reserved_for_this_image = candidates
                preview = "；".join(str(candidate.relative_to(source_dir)) for candidate in candidates[:5])
                ambiguity_message = (
                    f"{source_name}/{relative_image_path.as_posix()} 存在多个可匹配的标签文件，"
                    f"当前无法可靠配对。匹配方式：{match_type}。候选标签：{preview}"
                )
                break

        if ambiguity_message:
            ambiguous_matches.append(ambiguity_message)
            reserved_ambiguous_labels.update(reserved_for_this_image)
            continue

        if matched_label is None:
            missing_labels.append(f"{source_name}/{relative_image_path.as_posix()}")
            continue

        consumed_labels.add(matched_label)
        label_error = _validate_yolo_label(matched_label)
        if label_error:
            invalid_label_files.append(
                f"{source_name}/{matched_label.relative_to(source_dir).as_posix()} -> {label_error}"
            )
            continue

        output_relative_image_path = _build_output_relative_path(
            source_name,
            relative_image_path,
            used_output_paths,
        )
        paired_samples.append(
            PairedSample(
                source_name=source_name,
                image_path=image_path,
                label_path=matched_label,
                image_relative_path=relative_image_path.as_posix(),
                label_relative_path=matched_label.relative_to(source_dir).as_posix(),
                output_relative_image_path=output_relative_image_path.as_posix(),
                output_relative_label_path=output_relative_image_path.with_suffix(".txt").as_posix(),
            )
        )

    missing_images = [
        f"{source_name}/{label_path.relative_to(source_dir).as_posix()}"
        for label_path in label_paths
        if label_path not in consumed_labels and label_path not in reserved_ambiguous_labels
    ]

    return (
        len(image_paths),
        len(label_paths),
        paired_samples,
        missing_labels,
        missing_images,
        invalid_label_files,
        ambiguous_matches,
    )


def scan_raw_dataset(raw_dir: str | Path) -> DatasetScanSummary:
    raw_dir_path = Path(raw_dir).resolve()
    if not raw_dir_path.exists():
        raise DatasetSplitError(f"原始数据目录不存在：{raw_dir_path}")

    source_directories = _discover_source_directories(raw_dir_path)

    used_output_paths: set[str] = set()
    source_image_counts: dict[str, int] = {}
    source_label_counts: dict[str, int] = {}
    paired_samples: list[PairedSample] = []
    missing_labels: list[str] = []
    missing_images: list[str] = []
    invalid_label_files: list[str] = []
    ambiguous_matches: list[str] = []

    total_images = 0
    total_labels = 0

    for source_name, source_dir in source_directories.items():
        (
            image_count,
            label_count,
            source_pairs,
            source_missing_labels,
            source_missing_images,
            source_invalid_labels,
            source_ambiguous_matches,
        ) = _scan_source_directory(source_name, source_dir, used_output_paths)

        source_image_counts[source_name] = image_count
        source_label_counts[source_name] = label_count
        total_images += image_count
        total_labels += label_count

        paired_samples.extend(source_pairs)
        missing_labels.extend(source_missing_labels)
        missing_images.extend(source_missing_images)
        invalid_label_files.extend(source_invalid_labels)
        ambiguous_matches.extend(source_ambiguous_matches)

    warnings: list[str] = []
    if missing_labels:
        warnings.append(f"发现 {len(missing_labels)} 张图片缺少标签。")
    if missing_images:
        warnings.append(f"发现 {len(missing_images)} 个标签文件找不到对应图片。")
    if invalid_label_files:
        warnings.append(f"发现 {len(invalid_label_files)} 个标签文件无法解析。")
    if ambiguous_matches:
        warnings.append(f"发现 {len(ambiguous_matches)} 个样本存在多个候选标签，无法可靠配对。")

    return DatasetScanSummary(
        raw_dir=str(raw_dir_path),
        source_directories={name: str(path) for name, path in source_directories.items()},
        total_images=total_images,
        total_labels=total_labels,
        total_pairs=len(paired_samples),
        source_image_counts=source_image_counts,
        source_label_counts=source_label_counts,
        missing_labels=missing_labels,
        missing_images=missing_images,
        invalid_label_files=invalid_label_files,
        ambiguous_matches=ambiguous_matches,
        warnings=warnings,
        paired_samples=paired_samples,
    )


def _prepare_client_directory(client_dir: Path) -> None:
    try:
        if client_dir.exists():
            shutil.rmtree(client_dir)
        for split_name in ("train", "val", "test"):
            (client_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (client_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
    except Exception as exception:
        raise DatasetSplitError(f"创建目标目录失败：{client_dir}。原因：{exception}") from exception


def _copy_samples_to_split(client_dir: Path, split_name: str, samples: list[PairedSample]) -> int:
    copied_count = 0
    for sample in samples:
        image_target = client_dir / "images" / split_name / sample.output_relative_image_path
        label_target = client_dir / "labels" / split_name / sample.output_relative_label_path
        try:
            image_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample.image_path, image_target)
            shutil.copy2(sample.label_path, label_target)
            copied_count += 1
        except Exception as exception:
            raise DatasetSplitError(
                f"复制文件失败：{sample.image_path} -> {image_target}。原因：{exception}"
            ) from exception
    return copied_count


def _write_data_yaml(client_dir: Path, class_names: list[str], path_manager: PathManager) -> Path:
    yaml_path = client_dir / "data.yaml"
    names_map = {index: name for index, name in enumerate(class_names)}
    data = {
        "path": path_manager.to_yaml_path(client_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names_map,
        "nc": len(class_names),
    }

    try:
        with yaml_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)
    except Exception as exception:
        raise DatasetSplitError(f"生成 data.yaml 失败：{yaml_path}。原因：{exception}") from exception

    return yaml_path


def _format_sample_for_log(sample: PairedSample) -> str:
    return (
        f"源目录={sample.source_name} | "
        f"图片={sample.image_path} | "
        f"标签={sample.label_path} | "
        f"输出图片相对路径={sample.output_relative_image_path} | "
        f"输出标签相对路径={sample.output_relative_label_path}"
    )


def _write_dataset_split_log(
    path_manager: PathManager,
    scan_summary: DatasetScanSummary,
    *,
    class_names: list[str],
    class_names_message: str,
    seed: int,
    client_a_train_samples: list[PairedSample] | None = None,
    client_a_test_samples: list[PairedSample] | None = None,
    client_b_train_samples: list[PairedSample] | None = None,
    client_b_test_samples: list[PairedSample] | None = None,
    warnings: list[str] | None = None,
    error_message: str = "",
) -> Path:
    log_path = path_manager.dataset_split_log_file
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    warnings = warnings or []

    lines: list[str] = [
        "=" * 100,
        f"执行时间：{timestamp}",
        f"原始数据目录：{scan_summary.raw_dir}",
        f"随机种子：{seed}",
        f"扫描到的总图片数：{scan_summary.total_images}",
        f"扫描到的总标签数：{scan_summary.total_labels}",
        f"成功配对数：{scan_summary.total_pairs}",
        f"类别名称：{', '.join(class_names)}",
        f"类别说明：{class_names_message}",
        f"test 目录图片数：{scan_summary.source_image_counts.get('test', 0)}",
        f"valid 目录图片数：{scan_summary.source_image_counts.get('valid', 0)}",
        f"test 目录标签数：{scan_summary.source_label_counts.get('test', 0)}",
        f"valid 目录标签数：{scan_summary.source_label_counts.get('valid', 0)}",
    ]

    if warnings:
        lines.append("警告信息：")
        lines.extend(f"- {warning}" for warning in warnings)

    if error_message:
        lines.append("执行结果：失败")
        lines.append(f"失败原因：{error_message}")
    else:
        lines.append("执行结果：成功")

    lines.append("缺失标签的图片列表：")
    lines.extend(scan_summary.missing_labels or ["- 无"])

    lines.append("缺失图片的标签列表：")
    lines.extend(scan_summary.missing_images or ["- 无"])

    lines.append("无法解析的标签列表：")
    lines.extend(scan_summary.invalid_label_files or ["- 无"])

    lines.append("存在多个候选标签、无法可靠配对的样本列表：")
    lines.extend(scan_summary.ambiguous_matches or ["- 无"])

    if client_a_train_samples is not None:
        lines.append("最终进入 A train 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_a_train_samples)

    if client_a_test_samples is not None:
        lines.append("最终进入 A test / val 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_a_test_samples)

    if client_b_train_samples is not None:
        lines.append("最终进入 B train 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_b_train_samples)

    if client_b_test_samples is not None:
        lines.append("最终进入 B test / val 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_b_test_samples)

    lines.append("")
    path_manager.append_text_log(log_path, "\n".join(lines) + "\n")
    return log_path


def _build_result_details(
    scan_summary: DatasetScanSummary,
    *,
    path_manager: PathManager,
    class_names: list[str],
    default_class_names_used: bool,
    class_names_message: str,
    warnings: list[str],
    seed: int,
    log_path: Path | None,
    can_train: bool,
) -> dict[str, Any]:
    return {
        "raw_dir": scan_summary.raw_dir,
        "client_a_dir": str(path_manager.client_a_dir),
        "client_b_dir": str(path_manager.client_b_dir),
        "total_images_scanned": scan_summary.total_images,
        "total_labels_scanned": scan_summary.total_labels,
        "total_pairs": scan_summary.total_pairs,
        "selected_total_samples": min(scan_summary.total_pairs, EXPECTED_TOTAL_SAMPLES),
        "training_pool_count": TRAIN_POOL_SIZE if scan_summary.total_pairs >= TRAIN_POOL_SIZE else 0,
        "testing_pool_count": TEST_POOL_SIZE if scan_summary.total_pairs >= EXPECTED_TOTAL_SAMPLES else 0,
        "client_a_train_count": CLIENT_TRAIN_SIZE if can_train else 0,
        "client_a_val_count": CLIENT_TEST_SIZE if can_train else 0,
        "client_a_test_count": CLIENT_TEST_SIZE if can_train else 0,
        "client_b_train_count": CLIENT_TRAIN_SIZE if can_train else 0,
        "client_b_val_count": CLIENT_TEST_SIZE if can_train else 0,
        "client_b_test_count": CLIENT_TEST_SIZE if can_train else 0,
        "client_a_yaml": str(path_manager.default_client_a_yaml),
        "client_b_yaml": str(path_manager.default_client_b_yaml),
        "class_names": class_names,
        "default_class_names_used": default_class_names_used,
        "class_names_message": class_names_message,
        "source_image_counts": scan_summary.source_image_counts,
        "source_label_counts": scan_summary.source_label_counts,
        "missing_labels": scan_summary.missing_labels,
        "missing_images": scan_summary.missing_images,
        "invalid_label_files": scan_summary.invalid_label_files,
        "ambiguous_matches": scan_summary.ambiguous_matches,
        "warnings": warnings,
        "log_file": str(log_path) if log_path else "",
        "seed": seed,
        "can_train": can_train,
    }


def split_dataset_for_federated_training(
    raw_dir: str | Path,
    client_a_dir: str | Path,
    client_b_dir: str | Path,
    *,
    seed: int = 42,
    manual_class_names_text: str | None = None,
) -> DatasetSplitResult:
    path_manager = PathManager()
    path_manager.ensure_project_structure()

    raw_dir_path = Path(raw_dir).resolve()
    client_a_path = Path(client_a_dir).resolve()
    client_b_path = Path(client_b_dir).resolve()

    scan_summary = scan_raw_dataset(raw_dir_path)
    class_names, default_class_names_used, class_names_message = resolve_class_names(
        raw_dir_path,
        manual_class_names_text=manual_class_names_text,
    )

    warnings = list(scan_summary.warnings)
    if default_class_names_used:
        warnings.append(class_names_message)

    validation_messages: list[str] = []
    if scan_summary.total_images == 0:
        validation_messages.append("原始目录中没有扫描到任何图片文件，请检查数据是否已正确解压。")
    elif scan_summary.total_images < EXPECTED_TOTAL_SAMPLES:
        validation_messages.append(
            f"原始样本不足 524 张：当前只扫描到 {scan_summary.total_images} 张图片。"
        )

    if scan_summary.total_labels == 0:
        validation_messages.append(
            "没有扫描到任何 .txt 标签文件，请确认标签已放在 sheep_raw\\test 或 sheep_raw\\valid 对应位置。"
        )

    if scan_summary.total_pairs < EXPECTED_TOTAL_SAMPLES:
        validation_messages.append(
            f"成功配对样本不足 524 个：当前只有 {scan_summary.total_pairs} 个，无法按固定规则完成 400 训练 + 124 测试 的切分。"
        )

    if scan_summary.total_pairs < TRAIN_POOL_SIZE:
        validation_messages.append(
            f"成功配对样本不足 400 个：当前只有 {scan_summary.total_pairs} 个，禁止继续训练。"
        )

    if validation_messages:
        error_message = "；".join(validation_messages)
        log_path = _write_dataset_split_log(
            path_manager,
            scan_summary,
            class_names=class_names,
            class_names_message=class_names_message,
            seed=seed,
            warnings=warnings,
            error_message=error_message,
        )
        raise DatasetSplitError(
            error_message,
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                class_names=class_names,
                default_class_names_used=default_class_names_used,
                class_names_message=class_names_message,
                warnings=warnings,
                seed=seed,
                log_path=log_path,
                can_train=False,
            ),
            log_path=str(log_path),
        )

    selected_samples = list(scan_summary.paired_samples)
    random.Random(seed).shuffle(selected_samples)
    if len(selected_samples) > EXPECTED_TOTAL_SAMPLES:
        ignored_count = len(selected_samples) - EXPECTED_TOTAL_SAMPLES
        warnings.append(
            f"成功配对样本共 {len(selected_samples)} 个，本轮按固定规则只使用前 524 个样本，额外 {ignored_count} 个样本未参与本次切分。"
        )
        selected_samples = selected_samples[:EXPECTED_TOTAL_SAMPLES]

    training_samples = selected_samples[:TRAIN_POOL_SIZE]
    testing_samples = selected_samples[TRAIN_POOL_SIZE:TRAIN_POOL_SIZE + TEST_POOL_SIZE]

    if len(training_samples) != TRAIN_POOL_SIZE or len(testing_samples) != TEST_POOL_SIZE:
        error_message = (
            f"固定切分数量校验失败：训练样本 {len(training_samples)} 个，测试样本 {len(testing_samples)} 个。"
        )
        log_path = _write_dataset_split_log(
            path_manager,
            scan_summary,
            class_names=class_names,
            class_names_message=class_names_message,
            seed=seed,
            warnings=warnings,
            error_message=error_message,
        )
        raise DatasetSplitError(
            error_message,
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                class_names=class_names,
                default_class_names_used=default_class_names_used,
                class_names_message=class_names_message,
                warnings=warnings,
                seed=seed,
                log_path=log_path,
                can_train=False,
            ),
            log_path=str(log_path),
        )

    client_a_train_samples = training_samples[:CLIENT_TRAIN_SIZE]
    client_b_train_samples = training_samples[CLIENT_TRAIN_SIZE:]
    client_a_test_samples = testing_samples[:CLIENT_TEST_SIZE]
    client_b_test_samples = testing_samples[CLIENT_TEST_SIZE:]

    if (
        len(client_a_train_samples) != CLIENT_TRAIN_SIZE
        or len(client_b_train_samples) != CLIENT_TRAIN_SIZE
        or len(client_a_test_samples) != CLIENT_TEST_SIZE
        or len(client_b_test_samples) != CLIENT_TEST_SIZE
    ):
        error_message = "A/B 固定切分数量校验失败，请检查切分逻辑。"
        log_path = _write_dataset_split_log(
            path_manager,
            scan_summary,
            class_names=class_names,
            class_names_message=class_names_message,
            seed=seed,
            warnings=warnings,
            error_message=error_message,
        )
        raise DatasetSplitError(
            error_message,
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                class_names=class_names,
                default_class_names_used=default_class_names_used,
                class_names_message=class_names_message,
                warnings=warnings,
                seed=seed,
                log_path=log_path,
                can_train=False,
            ),
            log_path=str(log_path),
        )

    try:
        _prepare_client_directory(client_a_path)
        _prepare_client_directory(client_b_path)

        _copy_samples_to_split(client_a_path, "train", client_a_train_samples)
        _copy_samples_to_split(client_a_path, "test", client_a_test_samples)
        _copy_samples_to_split(client_a_path, "val", client_a_test_samples)

        _copy_samples_to_split(client_b_path, "train", client_b_train_samples)
        _copy_samples_to_split(client_b_path, "test", client_b_test_samples)
        _copy_samples_to_split(client_b_path, "val", client_b_test_samples)

        client_a_yaml = _write_data_yaml(client_a_path, class_names, path_manager)
        client_b_yaml = _write_data_yaml(client_b_path, class_names, path_manager)
    except DatasetSplitError as exception:
        log_path = _write_dataset_split_log(
            path_manager,
            scan_summary,
            class_names=class_names,
            class_names_message=class_names_message,
            seed=seed,
            client_a_train_samples=client_a_train_samples,
            client_a_test_samples=client_a_test_samples,
            client_b_train_samples=client_b_train_samples,
            client_b_test_samples=client_b_test_samples,
            warnings=warnings,
            error_message=str(exception),
        )
        raise DatasetSplitError(
            str(exception),
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                class_names=class_names,
                default_class_names_used=default_class_names_used,
                class_names_message=class_names_message,
                warnings=warnings,
                seed=seed,
                log_path=log_path,
                can_train=False,
            ),
            log_path=str(log_path),
        ) from exception

    log_path = _write_dataset_split_log(
        path_manager,
        scan_summary,
        class_names=class_names,
        class_names_message=class_names_message,
        seed=seed,
        client_a_train_samples=client_a_train_samples,
        client_a_test_samples=client_a_test_samples,
        client_b_train_samples=client_b_train_samples,
        client_b_test_samples=client_b_test_samples,
        warnings=warnings,
    )

    return DatasetSplitResult(
        raw_dir=str(raw_dir_path),
        client_a_dir=str(client_a_path),
        client_b_dir=str(client_b_path),
        total_images_scanned=scan_summary.total_images,
        total_labels_scanned=scan_summary.total_labels,
        total_pairs=scan_summary.total_pairs,
        selected_total_samples=len(selected_samples),
        training_pool_count=len(training_samples),
        testing_pool_count=len(testing_samples),
        client_a_train_count=len(client_a_train_samples),
        client_a_val_count=len(client_a_test_samples),
        client_a_test_count=len(client_a_test_samples),
        client_b_train_count=len(client_b_train_samples),
        client_b_val_count=len(client_b_test_samples),
        client_b_test_count=len(client_b_test_samples),
        client_a_yaml=str(client_a_yaml),
        client_b_yaml=str(client_b_yaml),
        class_names=class_names,
        default_class_names_used=default_class_names_used,
        class_names_message=class_names_message,
        source_image_counts=scan_summary.source_image_counts,
        source_label_counts=scan_summary.source_label_counts,
        missing_labels=scan_summary.missing_labels,
        missing_images=scan_summary.missing_images,
        invalid_label_files=scan_summary.invalid_label_files,
        ambiguous_matches=scan_summary.ambiguous_matches,
        warnings=warnings,
        log_file=str(log_path),
        seed=seed,
        can_train=True,
    )


def prepare_dataset_with_defaults(
    *,
    raw_dir: str | Path | None = None,
    seed: int = 42,
    manual_class_names_text: str | None = None,
    path_manager: PathManager | None = None,
) -> DatasetSplitResult:
    path_manager = path_manager or PathManager()
    return split_dataset_for_federated_training(
        raw_dir=path_manager.resolve_path(raw_dir, path_manager.raw_dataset_dir),
        client_a_dir=path_manager.client_a_dir,
        client_b_dir=path_manager.client_b_dir,
        seed=seed,
        manual_class_names_text=manual_class_names_text,
    )


def build_split_result_lines(result: DatasetSplitResult | dict[str, Any]) -> list[str]:
    result_dict = result if isinstance(result, dict) else result.to_dict()
    lines = [
        "数据切分完成。",
        f"总扫描图片数：{result_dict.get('total_images_scanned', 0)}",
        f"总扫描标签数：{result_dict.get('total_labels_scanned', 0)}",
        f"总配对样本数：{result_dict.get('total_pairs', 0)}",
        f"训练样本数：{result_dict.get('training_pool_count', 0)}",
        f"测试样本数：{result_dict.get('testing_pool_count', 0)}",
        f"A train 数量：{result_dict.get('client_a_train_count', 0)}",
        f"A val 数量：{result_dict.get('client_a_val_count', 0)}",
        f"A test 数量：{result_dict.get('client_a_test_count', 0)}",
        f"B train 数量：{result_dict.get('client_b_train_count', 0)}",
        f"B val 数量：{result_dict.get('client_b_val_count', 0)}",
        f"B test 数量：{result_dict.get('client_b_test_count', 0)}",
        f"客户端 A data.yaml：{result_dict.get('client_a_yaml', '')}",
        f"客户端 B data.yaml：{result_dict.get('client_b_yaml', '')}",
        f"类别说明：{result_dict.get('class_names_message', '')}",
        f"切分日志：{result_dict.get('log_file', '')}",
    ]

    warnings = result_dict.get("warnings") or []
    if warnings:
        lines.append("警告信息：")
        lines.extend(f"- {warning}" for warning in warnings)

    return lines
