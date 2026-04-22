from __future__ import annotations

import argparse
import random
import shutil
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from dataset_splitter import DatasetSplitError
from path_manager import IMAGE_EXTENSIONS, PathManager


CUSTOM_REQUIRED_PAIR_COUNT = 1208
CUSTOM_CLIENT_TRAIN_COUNT = 500
CUSTOM_SHARED_VAL_COUNT = 208
CUSTOM_QUICK_TEST_COUNT = 10
CUSTOM_SPLIT_SEED = 42


@dataclass
class CustomPairedSample:
    image_path: Path
    label_path: Path
    relative_image_path: str
    relative_label_path: str

    def to_dict(self) -> dict[str, str]:
        return {
            "image_path": str(self.image_path),
            "label_path": str(self.label_path),
            "relative_image_path": self.relative_image_path,
            "relative_label_path": self.relative_label_path,
        }


@dataclass
class CustomSplitScanSummary:
    source_dataset_dir: str
    source_images_dir: str
    source_labels_dir: str
    total_images: int
    total_labels: int
    paired_count: int
    missing_label_images: list[str] = field(default_factory=list)
    orphan_label_files: list[str] = field(default_factory=list)
    invalid_label_files: list[str] = field(default_factory=list)
    paired_samples: list[CustomPairedSample] = field(default_factory=list)

    def to_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if include_samples:
            data["paired_samples"] = [sample.to_dict() for sample in self.paired_samples]
        else:
            data.pop("paired_samples", None)
        return data


@dataclass
class CustomSplitResult:
    source_dataset_dir: str
    source_images_dir: str
    source_labels_dir: str
    output_root: str
    total_images: int
    total_labels: int
    paired_count: int
    selected_count: int
    client_a_train_count: int
    client_b_train_count: int
    shared_val_count: int
    client_a_test_count: int
    client_b_test_count: int
    client_a_yaml: str
    client_b_yaml: str
    split_report_file: str
    log_file: str
    seed: int
    nc: int
    class_names: list[str]
    default_class_names_used: bool
    class_names_message: str
    warnings: list[str]
    missing_label_images: list[str]
    orphan_label_files: list[str]
    invalid_label_files: list[str]
    can_train: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_relative_key(relative_path: Path) -> str:
    return relative_path.with_suffix("").as_posix().lower()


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
            int(float(parts[0]))
            for value in parts[1:5]:
                float(value)
        except ValueError:
            return f"第 {line_number} 行包含无法解析的数字内容，无法识别为 YOLO 检测标签。"
    return None


def _resolve_source_paths(dataset_dir: Path) -> tuple[Path, Path]:
    if not dataset_dir.exists():
        raise DatasetSplitError(f"标准 YOLOv8 数据集目录不存在：{dataset_dir}")

    images_dir = dataset_dir / "train" / "images"
    labels_dir = dataset_dir / "train" / "labels"

    if not images_dir.exists():
        raise DatasetSplitError(f"未找到原始图片目录：{images_dir}")
    if not labels_dir.exists():
        raise DatasetSplitError(f"未找到原始标签目录：{labels_dir}")

    return images_dir.resolve(), labels_dir.resolve()


def _load_dataset_metadata(dataset_dir: Path) -> tuple[int, list[str], bool, str]:
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        return 1, ["sheep"], True, "未读取到原始 data.yaml，已默认使用 sheep 单类别。"

    try:
        with yaml_path.open("r", encoding="utf-8") as file:
            content = yaml.safe_load(file) or {}
    except Exception:
        return 1, ["sheep"], True, "原始 data.yaml 读取失败，已默认使用 sheep 单类别。"

    names = content.get("names")
    if isinstance(names, dict) and names:
        ordered_keys = sorted(
            names.keys(),
            key=lambda item: int(item) if str(item).isdigit() else str(item),
        )
        class_names = [str(names[key]) for key in ordered_keys]
    elif isinstance(names, list) and names:
        class_names = [str(item) for item in names]
    else:
        class_names = []

    if not class_names:
        return 1, ["sheep"], True, "原始 data.yaml 中未检测到有效类别定义，已默认使用 sheep 单类别。"

    nc_value = content.get("nc")
    try:
        nc = int(nc_value) if nc_value is not None else len(class_names)
    except (TypeError, ValueError):
        nc = len(class_names)

    if nc != len(class_names):
        nc = len(class_names)

    return nc, class_names, False, f"已从原始 data.yaml 继承类别定义：{', '.join(class_names)}"


def scan_standard_yolo_train_dataset(dataset_dir: str | Path) -> CustomSplitScanSummary:
    dataset_path = Path(dataset_dir).resolve()
    images_dir, labels_dir = _resolve_source_paths(dataset_path)

    image_files = sorted(
        path for path in images_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    label_files = sorted(path for path in labels_dir.rglob("*.txt") if path.is_file())

    if not image_files:
        raise DatasetSplitError(f"原始图片目录为空：{images_dir}")

    image_index: dict[str, Path] = {}
    label_index: dict[str, Path] = {}
    duplicate_images: list[str] = []
    duplicate_labels: list[str] = []

    for image_path in image_files:
        relative_path = image_path.relative_to(images_dir)
        key = _normalize_relative_key(relative_path)
        if key in image_index:
            duplicate_images.append(relative_path.as_posix())
        else:
            image_index[key] = image_path

    for label_path in label_files:
        relative_path = label_path.relative_to(labels_dir)
        key = _normalize_relative_key(relative_path)
        if key in label_index:
            duplicate_labels.append(relative_path.as_posix())
        else:
            label_index[key] = label_path

    if duplicate_images:
        raise DatasetSplitError(
            "原始图片目录中存在重复的同名样本，无法可靠切分。重复图片包括："
            + "；".join(duplicate_images[:20])
        )
    if duplicate_labels:
        raise DatasetSplitError(
            "原始标签目录中存在重复的同名标签，无法可靠切分。重复标签包括："
            + "；".join(duplicate_labels[:20])
        )

    missing_label_images: list[str] = []
    orphan_label_files: list[str] = []
    invalid_label_files: list[str] = []
    paired_samples: list[CustomPairedSample] = []
    matched_label_keys: set[str] = set()

    for key, image_path in image_index.items():
        label_path = label_index.get(key)
        relative_image_path = image_path.relative_to(images_dir).as_posix()
        if label_path is None:
            missing_label_images.append(relative_image_path)
            continue
        matched_label_keys.add(key)

        label_error = _validate_yolo_label(label_path)
        if label_error:
            invalid_label_files.append(f"{label_path.relative_to(labels_dir).as_posix()} -> {label_error}")
            continue

        paired_samples.append(
            CustomPairedSample(
                image_path=image_path,
                label_path=label_path,
                relative_image_path=relative_image_path,
                relative_label_path=label_path.relative_to(labels_dir).as_posix(),
            )
        )

    for key, label_path in label_index.items():
        if key not in matched_label_keys:
            orphan_label_files.append(label_path.relative_to(labels_dir).as_posix())

    return CustomSplitScanSummary(
        source_dataset_dir=str(dataset_path),
        source_images_dir=str(images_dir),
        source_labels_dir=str(labels_dir),
        total_images=len(image_files),
        total_labels=len(label_files),
        paired_count=len(paired_samples),
        missing_label_images=sorted(missing_label_images),
        orphan_label_files=sorted(orphan_label_files),
        invalid_label_files=sorted(invalid_label_files),
        paired_samples=paired_samples,
    )


def _prepare_output_directories(path_manager: PathManager) -> None:
    output_root = path_manager.custom_split_dir.resolve()
    protected_paths = {
        path_manager.root_dir.resolve(),
        path_manager.datasets_dir.resolve(),
        path_manager.raw_dataset_dir.resolve(),
    }
    if output_root in protected_paths:
        raise DatasetSplitError(f"自定义切分输出目录不安全，禁止清理：{output_root}")

    if output_root.exists():
        shutil.rmtree(output_root)

    directories = [
        path_manager.custom_split_client_a_dir / "train" / "images",
        path_manager.custom_split_client_a_dir / "train" / "labels",
        path_manager.custom_split_client_a_dir / "test" / "images",
        path_manager.custom_split_client_a_dir / "test" / "labels",
        path_manager.custom_split_client_b_dir / "train" / "images",
        path_manager.custom_split_client_b_dir / "train" / "labels",
        path_manager.custom_split_client_b_dir / "test" / "images",
        path_manager.custom_split_client_b_dir / "test" / "labels",
        path_manager.custom_split_shared_val_dir / "images",
        path_manager.custom_split_shared_val_dir / "labels",
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def _copy_samples(
    samples: list[CustomPairedSample],
    *,
    images_root: Path,
    labels_root: Path,
) -> None:
    for sample in samples:
        image_target = images_root / sample.relative_image_path
        label_target = labels_root / sample.relative_label_path
        try:
            image_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample.image_path, image_target)
            shutil.copy2(sample.label_path, label_target)
        except Exception as exception:
            raise DatasetSplitError(
                f"复制文件失败：{sample.image_path} -> {image_target}。原因：{exception}"
            ) from exception


def _write_client_data_yaml(
    *,
    path_manager: PathManager,
    client_dir: Path,
    client_name: str,
    nc: int,
    class_names: list[str],
) -> Path:
    yaml_path = client_dir / "data.yaml"
    yaml_content = {
        "path": path_manager.to_yaml_path(path_manager.custom_split_dir),
        "train": f"{client_name}/train/images",
        "val": "shared_val/images",
        "test": f"{client_name}/test/images",
        "nc": int(nc),
        "names": class_names,
    }

    try:
        with yaml_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                yaml_content,
                file,
                allow_unicode=True,
                sort_keys=False,
            )
    except Exception as exception:
        raise DatasetSplitError(f"生成 data.yaml 失败：{yaml_path}。原因：{exception}") from exception

    return yaml_path.resolve()


def _format_sample_for_log(sample: CustomPairedSample) -> str:
    return (
        f"图片={sample.relative_image_path} | "
        f"标签={sample.relative_label_path}"
    )


def _build_result_details(
    scan_summary: CustomSplitScanSummary,
    *,
    path_manager: PathManager,
    nc: int,
    class_names: list[str],
    default_class_names_used: bool,
    class_names_message: str,
    warnings: list[str],
    seed: int,
    log_path: Path | None,
    can_train: bool,
) -> dict[str, Any]:
    return {
        "source_dataset_dir": scan_summary.source_dataset_dir,
        "source_images_dir": scan_summary.source_images_dir,
        "source_labels_dir": scan_summary.source_labels_dir,
        "output_root": str(path_manager.custom_split_dir.resolve()),
        "total_images": scan_summary.total_images,
        "total_labels": scan_summary.total_labels,
        "paired_count": scan_summary.paired_count,
        "selected_count": CUSTOM_REQUIRED_PAIR_COUNT if can_train else 0,
        "client_a_train_count": CUSTOM_CLIENT_TRAIN_COUNT if can_train else 0,
        "client_b_train_count": CUSTOM_CLIENT_TRAIN_COUNT if can_train else 0,
        "shared_val_count": CUSTOM_SHARED_VAL_COUNT if can_train else 0,
        "client_a_test_count": CUSTOM_QUICK_TEST_COUNT if can_train else 0,
        "client_b_test_count": CUSTOM_QUICK_TEST_COUNT if can_train else 0,
        "client_a_yaml": str(path_manager.default_custom_client_a_yaml),
        "client_b_yaml": str(path_manager.default_custom_client_b_yaml),
        "split_report_file": str(path_manager.custom_split_report_file),
        "log_file": str(log_path) if log_path else "",
        "seed": seed,
        "nc": nc,
        "class_names": class_names,
        "default_class_names_used": default_class_names_used,
        "class_names_message": class_names_message,
        "warnings": warnings,
        "missing_label_images": scan_summary.missing_label_images,
        "orphan_label_files": scan_summary.orphan_label_files,
        "invalid_label_files": scan_summary.invalid_label_files,
        "can_train": can_train,
    }


def _write_custom_split_log(
    *,
    path_manager: PathManager,
    scan_summary: CustomSplitScanSummary,
    seed: int,
    class_names_message: str,
    warnings: list[str],
    client_a_train_samples: list[CustomPairedSample] | None = None,
    client_b_train_samples: list[CustomPairedSample] | None = None,
    shared_val_samples: list[CustomPairedSample] | None = None,
    client_a_test_samples: list[CustomPairedSample] | None = None,
    client_b_test_samples: list[CustomPairedSample] | None = None,
    error_message: str = "",
) -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 100,
        f"执行时间：{timestamp}",
        f"源数据集目录：{scan_summary.source_dataset_dir}",
        f"源图片目录：{scan_summary.source_images_dir}",
        f"源标签目录：{scan_summary.source_labels_dir}",
        f"随机种子：{seed}",
        f"扫描到的总图片数：{scan_summary.total_images}",
        f"扫描到的总标签数：{scan_summary.total_labels}",
        f"成功配对数：{scan_summary.paired_count}",
        f"类别说明：{class_names_message}",
        f"输出目录：{path_manager.custom_split_dir.resolve()}",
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
    lines.extend(scan_summary.missing_label_images or ["- 无"])

    lines.append("无对应图片的标签列表：")
    lines.extend(scan_summary.orphan_label_files or ["- 无"])

    lines.append("无法解析的标签列表：")
    lines.extend(scan_summary.invalid_label_files or ["- 无"])

    if client_a_train_samples is not None:
        lines.append("最终进入 client_a/train 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_a_train_samples)

    if client_b_train_samples is not None:
        lines.append("最终进入 client_b/train 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_b_train_samples)

    if shared_val_samples is not None:
        lines.append("最终进入 shared_val 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in shared_val_samples)

    if client_a_test_samples is not None:
        lines.append("最终进入 client_a/test 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_a_test_samples)

    if client_b_test_samples is not None:
        lines.append("最终进入 client_b/test 的文件列表：")
        lines.extend(_format_sample_for_log(sample) for sample in client_b_test_samples)

    lines.append("")
    return path_manager.append_text_log(path_manager.custom_split_log_file, "\n".join(lines) + "\n")


def _write_split_report(
    *,
    path_manager: PathManager,
    scan_summary: CustomSplitScanSummary,
    seed: int,
    client_a_train_samples: list[CustomPairedSample],
    client_b_train_samples: list[CustomPairedSample],
    shared_val_samples: list[CustomPairedSample],
    client_a_test_samples: list[CustomPairedSample],
    client_b_test_samples: list[CustomPairedSample],
    nc: int,
    class_names: list[str],
    default_class_names_used: bool,
    class_names_message: str,
    warnings: list[str],
) -> Path:
    report = {
        "source_dataset_dir": scan_summary.source_dataset_dir,
        "source_images_dir": scan_summary.source_images_dir,
        "source_labels_dir": scan_summary.source_labels_dir,
        "total_images": scan_summary.total_images,
        "total_labels": scan_summary.total_labels,
        "paired_count": scan_summary.paired_count,
        "missing_label_images": scan_summary.missing_label_images,
        "orphan_label_files": scan_summary.orphan_label_files,
        "invalid_label_files": scan_summary.invalid_label_files,
        "seed": seed,
        "selected_count": CUSTOM_REQUIRED_PAIR_COUNT,
        "client_a_train_count": len(client_a_train_samples),
        "client_b_train_count": len(client_b_train_samples),
        "shared_val_count": len(shared_val_samples),
        "client_a_test_count": len(client_a_test_samples),
        "client_b_test_count": len(client_b_test_samples),
        "nc": nc,
        "class_names": class_names,
        "default_class_names_used": default_class_names_used,
        "class_names_message": class_names_message,
        "warnings": warnings,
        "output_root": str(path_manager.custom_split_dir.resolve()),
        "client_a_yaml": str(path_manager.default_custom_client_a_yaml.resolve()),
        "client_b_yaml": str(path_manager.default_custom_client_b_yaml.resolve()),
        "client_a_train_files": [sample.relative_image_path for sample in client_a_train_samples],
        "client_b_train_files": [sample.relative_image_path for sample in client_b_train_samples],
        "shared_val_files": [sample.relative_image_path for sample in shared_val_samples],
        "client_a_test_files": [sample.relative_image_path for sample in client_a_test_samples],
        "client_b_test_files": [sample.relative_image_path for sample in client_b_test_samples],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    path_manager.write_json(path_manager.custom_split_report_file, report)
    return path_manager.custom_split_report_file.resolve()


def prepare_custom_split(
    *,
    dataset_dir: str | Path,
    seed: int = CUSTOM_SPLIT_SEED,
    path_manager: PathManager | None = None,
) -> CustomSplitResult:
    path_manager = path_manager or PathManager()
    path_manager.ensure_project_structure()

    dataset_path = Path(dataset_dir).resolve()
    scan_summary = scan_standard_yolo_train_dataset(dataset_path)
    nc, class_names, default_class_names_used, class_names_message = _load_dataset_metadata(dataset_path)
    warnings: list[str] = []

    if default_class_names_used:
        warnings.append(class_names_message)

    validation_messages: list[str] = []
    if scan_summary.total_images == 0:
        validation_messages.append("原始图片目录为空，无法执行自定义切分。")
    if scan_summary.total_labels == 0:
        validation_messages.append("原始标签目录为空，无法执行自定义切分。")
    if scan_summary.paired_count < CUSTOM_REQUIRED_PAIR_COUNT:
        validation_messages.append(
            f"成功配对样本不足 {CUSTOM_REQUIRED_PAIR_COUNT} 对：当前只有 {scan_summary.paired_count} 对，"
            "无法按 500/500/208 规则生成双模型训练数据。"
        )

    if validation_messages:
        error_message = "；".join(validation_messages)
        log_path = _write_custom_split_log(
            path_manager=path_manager,
            scan_summary=scan_summary,
            seed=seed,
            class_names_message=class_names_message,
            warnings=warnings,
            error_message=error_message,
        )
        raise DatasetSplitError(
            error_message,
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                nc=nc,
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
    rng = random.Random(seed)
    rng.shuffle(selected_samples)

    if len(selected_samples) > CUSTOM_REQUIRED_PAIR_COUNT:
        ignored_count = len(selected_samples) - CUSTOM_REQUIRED_PAIR_COUNT
        warnings.append(
            f"成功配对样本共 {len(selected_samples)} 对，本轮按固定规则只使用前 {CUSTOM_REQUIRED_PAIR_COUNT} 对，"
            f"额外 {ignored_count} 对样本未参与本次切分。"
        )
        selected_samples = selected_samples[:CUSTOM_REQUIRED_PAIR_COUNT]

    client_a_train_samples = selected_samples[:CUSTOM_CLIENT_TRAIN_COUNT]
    client_b_train_samples = selected_samples[
        CUSTOM_CLIENT_TRAIN_COUNT:CUSTOM_CLIENT_TRAIN_COUNT * 2
    ]
    shared_val_samples = selected_samples[
        CUSTOM_CLIENT_TRAIN_COUNT * 2:CUSTOM_CLIENT_TRAIN_COUNT * 2 + CUSTOM_SHARED_VAL_COUNT
    ]

    if (
        len(client_a_train_samples) != CUSTOM_CLIENT_TRAIN_COUNT
        or len(client_b_train_samples) != CUSTOM_CLIENT_TRAIN_COUNT
        or len(shared_val_samples) != CUSTOM_SHARED_VAL_COUNT
    ):
        error_message = (
            "自定义切分数量校验失败："
            f"A train={len(client_a_train_samples)}，"
            f"B train={len(client_b_train_samples)}，"
            f"shared val={len(shared_val_samples)}。"
        )
        log_path = _write_custom_split_log(
            path_manager=path_manager,
            scan_summary=scan_summary,
            seed=seed,
            class_names_message=class_names_message,
            warnings=warnings,
            error_message=error_message,
        )
        raise DatasetSplitError(
            error_message,
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                nc=nc,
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

    client_a_test_samples = random.Random(seed + 1).sample(client_a_train_samples, CUSTOM_QUICK_TEST_COUNT)
    client_b_test_samples = random.Random(seed + 2).sample(client_b_train_samples, CUSTOM_QUICK_TEST_COUNT)

    try:
        _prepare_output_directories(path_manager)

        _copy_samples(
            client_a_train_samples,
            images_root=path_manager.custom_split_client_a_dir / "train" / "images",
            labels_root=path_manager.custom_split_client_a_dir / "train" / "labels",
        )
        _copy_samples(
            client_b_train_samples,
            images_root=path_manager.custom_split_client_b_dir / "train" / "images",
            labels_root=path_manager.custom_split_client_b_dir / "train" / "labels",
        )
        _copy_samples(
            shared_val_samples,
            images_root=path_manager.custom_split_shared_val_dir / "images",
            labels_root=path_manager.custom_split_shared_val_dir / "labels",
        )
        _copy_samples(
            client_a_test_samples,
            images_root=path_manager.custom_split_client_a_dir / "test" / "images",
            labels_root=path_manager.custom_split_client_a_dir / "test" / "labels",
        )
        _copy_samples(
            client_b_test_samples,
            images_root=path_manager.custom_split_client_b_dir / "test" / "images",
            labels_root=path_manager.custom_split_client_b_dir / "test" / "labels",
        )

        client_a_yaml = _write_client_data_yaml(
            path_manager=path_manager,
            client_dir=path_manager.custom_split_client_a_dir,
            client_name="client_a",
            nc=nc,
            class_names=class_names,
        )
        client_b_yaml = _write_client_data_yaml(
            path_manager=path_manager,
            client_dir=path_manager.custom_split_client_b_dir,
            client_name="client_b",
            nc=nc,
            class_names=class_names,
        )
        split_report_path = _write_split_report(
            path_manager=path_manager,
            scan_summary=scan_summary,
            seed=seed,
            client_a_train_samples=client_a_train_samples,
            client_b_train_samples=client_b_train_samples,
            shared_val_samples=shared_val_samples,
            client_a_test_samples=client_a_test_samples,
            client_b_test_samples=client_b_test_samples,
            nc=nc,
            class_names=class_names,
            default_class_names_used=default_class_names_used,
            class_names_message=class_names_message,
            warnings=warnings,
        )
    except DatasetSplitError as exception:
        log_path = _write_custom_split_log(
            path_manager=path_manager,
            scan_summary=scan_summary,
            seed=seed,
            class_names_message=class_names_message,
            warnings=warnings,
            client_a_train_samples=client_a_train_samples,
            client_b_train_samples=client_b_train_samples,
            shared_val_samples=shared_val_samples,
            client_a_test_samples=client_a_test_samples,
            client_b_test_samples=client_b_test_samples,
            error_message=str(exception),
        )
        raise DatasetSplitError(
            str(exception),
            details=_build_result_details(
                scan_summary,
                path_manager=path_manager,
                nc=nc,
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

    log_path = _write_custom_split_log(
        path_manager=path_manager,
        scan_summary=scan_summary,
        seed=seed,
        class_names_message=class_names_message,
        warnings=warnings,
        client_a_train_samples=client_a_train_samples,
        client_b_train_samples=client_b_train_samples,
        shared_val_samples=shared_val_samples,
        client_a_test_samples=client_a_test_samples,
        client_b_test_samples=client_b_test_samples,
    )

    return CustomSplitResult(
        source_dataset_dir=str(dataset_path),
        source_images_dir=scan_summary.source_images_dir,
        source_labels_dir=scan_summary.source_labels_dir,
        output_root=str(path_manager.custom_split_dir.resolve()),
        total_images=scan_summary.total_images,
        total_labels=scan_summary.total_labels,
        paired_count=scan_summary.paired_count,
        selected_count=len(selected_samples),
        client_a_train_count=len(client_a_train_samples),
        client_b_train_count=len(client_b_train_samples),
        shared_val_count=len(shared_val_samples),
        client_a_test_count=len(client_a_test_samples),
        client_b_test_count=len(client_b_test_samples),
        client_a_yaml=str(client_a_yaml),
        client_b_yaml=str(client_b_yaml),
        split_report_file=str(split_report_path),
        log_file=str(log_path),
        seed=seed,
        nc=nc,
        class_names=class_names,
        default_class_names_used=default_class_names_used,
        class_names_message=class_names_message,
        warnings=warnings,
        missing_label_images=scan_summary.missing_label_images,
        orphan_label_files=scan_summary.orphan_label_files,
        invalid_label_files=scan_summary.invalid_label_files,
        can_train=True,
    )


def prepare_custom_split_with_defaults(
    *,
    dataset_dir: str | Path | None = None,
    seed: int = CUSTOM_SPLIT_SEED,
    path_manager: PathManager | None = None,
) -> CustomSplitResult:
    path_manager = path_manager or PathManager()
    return prepare_custom_split(
        dataset_dir=path_manager.resolve_path(dataset_dir, path_manager.standard_yolov8_dataset_dir),
        seed=seed,
        path_manager=path_manager,
    )


def build_custom_split_result_lines(result: CustomSplitResult | dict[str, Any]) -> list[str]:
    result_dict = result if isinstance(result, dict) else result.to_dict()
    lines = [
        "自定义切分完成。" if result_dict.get("can_train", False) else "自定义切分未完成。",
        f"源数据集目录：{result_dict.get('source_dataset_dir', '')}",
        f"原始图片数：{result_dict.get('total_images', 0)}",
        f"原始标签数：{result_dict.get('total_labels', 0)}",
        f"成功配对数：{result_dict.get('paired_count', 0)}",
        f"A train 数：{result_dict.get('client_a_train_count', 0)}",
        f"B train 数：{result_dict.get('client_b_train_count', 0)}",
        f"shared val 数：{result_dict.get('shared_val_count', 0)}",
        f"A quick test 数：{result_dict.get('client_a_test_count', 0)}",
        f"B quick test 数：{result_dict.get('client_b_test_count', 0)}",
        f"Client A data.yaml：{result_dict.get('client_a_yaml', '')}",
        f"Client B data.yaml：{result_dict.get('client_b_yaml', '')}",
        f"split_report.json：{result_dict.get('split_report_file', '')}",
        f"详细日志：{result_dict.get('log_file', '')}",
        f"类别说明：{result_dict.get('class_names_message', '')}",
        f"输出目录：{result_dict.get('output_root', '')}",
    ]

    warnings = result_dict.get("warnings") or []
    if warnings:
        lines.append("警告信息：")
        lines.extend(f"- {warning}" for warning in warnings)

    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="按 500/500/208 规则生成双模型训练数据")
    parser.add_argument(
        "--dataset-dir",
        default="",
        help="标准 YOLOv8 数据集根目录，默认使用 datasets\\sheep_raw\\aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8",
    )
    parser.add_argument("--seed", type=int, default=CUSTOM_SPLIT_SEED, help="随机种子，默认 42")
    args = parser.parse_args()

    path_manager = PathManager()
    path_manager.ensure_project_structure()

    try:
        result = prepare_custom_split_with_defaults(
            dataset_dir=args.dataset_dir or None,
            seed=args.seed,
            path_manager=path_manager,
        )
        for line in build_custom_split_result_lines(result):
            print(line)
        return 0
    except DatasetSplitError as exception:
        print(f"自定义切分失败：{exception}")
        if exception.details:
            for line in build_custom_split_result_lines(exception.details):
                print(line)
        if exception.log_path:
            print(f"详细切分日志：{exception.log_path}")
        return 1
    except Exception as exception:
        log_path = path_manager.write_error_log("标准 YOLOv8 自定义切分失败", exception)
        print(f"自定义切分失败：{exception}")
        print(f"详细错误日志：{log_path}")
        return 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
