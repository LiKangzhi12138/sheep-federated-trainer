from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dataset_splitter import (
    CLIENT_TEST_SIZE,
    CLIENT_TRAIN_SIZE,
    DatasetSplitError,
    TEST_POOL_SIZE,
    TRAIN_POOL_SIZE,
    build_split_result_lines,
    load_class_names_from_raw_dataset,
    prepare_dataset_with_defaults,
    summarize_dataset_yaml,
)
from path_manager import PathManager
from prepare_custom_split import (
    CUSTOM_CLIENT_TRAIN_COUNT,
    CUSTOM_QUICK_TEST_COUNT,
    CUSTOM_REQUIRED_PAIR_COUNT,
    CUSTOM_SHARED_VAL_COUNT,
    build_custom_split_result_lines,
    prepare_custom_split_with_defaults,
)
from result_parser import (
    RESULT_IMAGE_NAMES,
    append_training_history,
    collect_result_artifacts,
    discover_training_runs,
    load_training_history,
)
from runtime_utils import RuntimeEnvironmentError, detect_runtime_environment
from train_runner import (
    TRAINING_RESULT_PREFIX,
    TRAINING_STATUS_PREFIX,
    build_training_job,
    validate_job_request,
)


def initialize_state(path_manager: PathManager) -> None:
    defaults: dict[str, Any] = {
        "job_status": "未开始",
        "current_task_name": "",
        "current_output_dir": "",
        "training_logs": [],
        "latest_results": [],
        "split_result": None,
        "split_error_message": "",
        "split_log_path": "",
        "custom_split_result": None,
        "custom_split_error_message": "",
        "custom_split_log_path": "",
        "last_error_message": "",
        "last_status_payload": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "project_root" not in st.session_state:
        st.session_state["project_root"] = str(path_manager.root_dir)


def add_log_line(line: str) -> None:
    logs = st.session_state.get("training_logs", [])
    logs.append(line.rstrip())
    st.session_state["training_logs"] = logs[-500:]


def resolve_optional_path(raw_path: str | Path | None) -> Path | None:
    if raw_path is None:
        return None
    raw_value = str(raw_path).strip()
    if not raw_value:
        return None
    return Path(raw_value).expanduser().resolve()


def get_preferred_dataset_result() -> dict[str, Any]:
    for key in ("custom_split_result", "split_result"):
        result = st.session_state.get(key)
        if isinstance(result, dict) and result.get("can_train", False):
            return result

    for key in ("custom_split_result", "split_result"):
        result = st.session_state.get(key)
        if isinstance(result, dict):
            return result

    return {}


def get_selected_dataset_validation_message(
    path_manager: PathManager,
    training_config: dict[str, Any],
) -> str:
    client_a_yaml = resolve_optional_path(training_config.get("client_a_yaml"))
    client_b_yaml = resolve_optional_path(training_config.get("client_b_yaml"))

    checks = [
        (
            "旧规则客户端 A",
            client_a_yaml,
            path_manager.default_client_a_yaml.resolve(),
            st.session_state.get("split_result"),
            st.session_state.get("split_error_message", ""),
        ),
        (
            "旧规则客户端 B",
            client_b_yaml,
            path_manager.default_client_b_yaml.resolve(),
            st.session_state.get("split_result"),
            st.session_state.get("split_error_message", ""),
        ),
        (
            "自定义切分客户端 A",
            client_a_yaml,
            path_manager.default_custom_client_a_yaml.resolve(),
            st.session_state.get("custom_split_result"),
            st.session_state.get("custom_split_error_message", ""),
        ),
        (
            "自定义切分客户端 B",
            client_b_yaml,
            path_manager.default_custom_client_b_yaml.resolve(),
            st.session_state.get("custom_split_result"),
            st.session_state.get("custom_split_error_message", ""),
        ),
    ]

    messages: list[str] = []
    for label, selected_yaml, expected_yaml, split_result, error_message in checks:
        if selected_yaml == expected_yaml and isinstance(split_result, dict) and not split_result.get("can_train", False):
            messages.append(f"{label} 默认数据未通过校验：{error_message or '请先重新执行数据准备。'}")

    return "；".join(messages)


def render_quick_start(path_manager: PathManager) -> None:
    st.header("快速开始")
    st.code(
        "\n".join(
            [
                "1. 旧规则数据切分：python tools/prepare_dataset.py",
                "2. 标准 YOLOv8 自定义切分：python tools/prepare_custom_split.py",
                "3. 可视化训练：streamlit run tools/yolo_trainer_app.py",
                "4. 命令行训练 A：python tools/run_train.py --client a --device 0",
                "5. 命令行训练 B：python tools/run_train.py --client b --device 0",
            ]
        ),
        language="powershell",
    )
    st.caption(f"项目根目录：{path_manager.root_dir}")


def render_environment_status() -> Any:
    st.header("运行环境状态卡片")
    env_info = detect_runtime_environment()

    col1, col2, col3 = st.columns(3)
    col1.metric("Python 版本", env_info.python_version)
    col2.metric("torch 版本", env_info.torch_version)
    col3.metric("CUDA 是否可用", "是" if env_info.cuda_available else "否")

    col4, col5, col6 = st.columns(3)
    col4.metric("GPU 名称", env_info.gpu_name)
    col5.metric("推荐 device 值", env_info.recommended_device)
    col6.metric("建议使用 device=0", "是" if env_info.recommend_device_zero else "否")

    st.write(f"CUDA 版本：`{env_info.cuda_version}`")
    st.write(f"Conda 环境：`{env_info.conda_env_name}`")

    if env_info.torch_import_error:
        st.warning(
            "当前环境未能成功导入 torch。"
            f" 详细信息：{env_info.torch_import_error}。"
            " 如果你要使用 GPU，请先在 sheep-trainer 环境中安装支持 CUDA 的 PyTorch。"
        )
    elif env_info.cuda_available:
        st.success("已检测到可用 GPU，推荐优先使用 device=0 进行训练。")
    else:
        st.info("当前没有检测到可用 GPU，建议选择 device=cpu。")

    return env_info


def render_directory_overview(path_manager: PathManager) -> None:
    st.header("A. 首页与目录说明区")
    st.write(f"项目根目录：`{path_manager.root_dir}`")
    st.write(f"原始数据总目录：`{path_manager.raw_dataset_dir}`")
    st.write(f"原始 test 目录：`{path_manager.raw_test_dir}`")
    st.write(f"原始 valid 目录：`{path_manager.raw_valid_dir}`")
    st.write(f"标准 YOLOv8 数据集目录：`{path_manager.standard_yolov8_dataset_dir}`")
    st.write(f"标准 YOLOv8 train/images：`{path_manager.standard_yolov8_train_images_dir}`")
    st.write(f"标准 YOLOv8 train/labels：`{path_manager.standard_yolov8_train_labels_dir}`")
    st.write(f"客户端 A 数据目录：`{path_manager.client_a_dir}`")
    st.write(f"客户端 B 数据目录：`{path_manager.client_b_dir}`")
    st.write(f"自定义切分输出目录：`{path_manager.custom_split_dir}`")

    directory_df = pd.DataFrame(path_manager.directory_status_rows())
    st.dataframe(directory_df, use_container_width=True)

    if st.button("一键创建目录", type="primary", use_container_width=True):
        try:
            created_paths = path_manager.ensure_project_structure()
            if created_paths:
                st.success("目录创建完成：" + "；".join(str(path) for path in created_paths))
            else:
                st.info("所有关键目录都已经存在，无需重复创建。")
        except Exception as exception:
            log_path = path_manager.write_error_log("创建项目目录失败", exception)
            st.error(f"创建目录失败：{exception}")
            st.write(f"详细错误日志：`{log_path}`")

    st.write(f"基础模型推荐路径：`{path_manager.default_base_model_path}`")
    st.write(f"旧规则客户端 A data.yaml：`{path_manager.default_client_a_yaml}`")
    st.write(f"旧规则客户端 B data.yaml：`{path_manager.default_client_b_yaml}`")
    st.write(f"自定义切分客户端 A data.yaml：`{path_manager.default_custom_client_a_yaml}`")
    st.write(f"自定义切分客户端 B data.yaml：`{path_manager.default_custom_client_b_yaml}`")


def render_model_management(path_manager: PathManager) -> Path:
    st.header("B. 基础模型管理区")
    available_models = path_manager.list_base_models()
    default_index = available_models.index("yolov8n.pt") if "yolov8n.pt" in available_models else 0

    if not available_models:
        st.warning("当前基础模型目录中没有扫描到 .pt 文件，你也可以手动输入绝对路径。")

    selected_model = st.selectbox(
        "从基础模型目录中选择 .pt 文件",
        options=available_models if available_models else ["yolov8n.pt"],
        index=default_index if available_models else 0,
    )
    manual_model_path = st.text_input(
        "或者手动输入基础模型绝对路径",
        value="",
        placeholder=str(path_manager.default_base_model_path),
    )

    effective_model_path = path_manager.resolve_model_path(selected_model, manual_model_path)
    st.write(f"当前训练将使用的模型路径：`{effective_model_path}`")
    if effective_model_path.exists():
        st.success("模型文件存在，可以用于训练。")
    else:
        st.error("模型文件不存在，请确认 yolov8n.pt 已放到 models/base 中，或者手动路径填写正确。")

    st.write(f"最终模型会导出到：`{path_manager.trained_model_dir}`")
    return effective_model_path


def render_issue_expander(title: str, items: list[str], empty_text: str) -> None:
    with st.expander(title):
        if items:
            st.code("\n".join(items), language="text")
        else:
            st.write(empty_text)


def render_split_summary(split_result: dict[str, Any]) -> None:
    stats_rows = [
        {"统计项": "总扫描图片数", "数值": split_result.get("total_images_scanned", 0)},
        {"统计项": "总扫描标签数", "数值": split_result.get("total_labels_scanned", 0)},
        {"统计项": "总配对样本数", "数值": split_result.get("total_pairs", 0)},
        {"统计项": "训练样本数", "数值": split_result.get("training_pool_count", 0)},
        {"统计项": "测试样本数", "数值": split_result.get("testing_pool_count", 0)},
        {"统计项": "A train 数量", "数值": split_result.get("client_a_train_count", 0)},
        {"统计项": "A val 数量", "数值": split_result.get("client_a_val_count", 0)},
        {"统计项": "A test 数量", "数值": split_result.get("client_a_test_count", 0)},
        {"统计项": "B train 数量", "数值": split_result.get("client_b_train_count", 0)},
        {"统计项": "B val 数量", "数值": split_result.get("client_b_val_count", 0)},
        {"统计项": "B test 数量", "数值": split_result.get("client_b_test_count", 0)},
    ]
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

    source_rows = [
        {
            "源目录": "test",
            "图片数": split_result.get("source_image_counts", {}).get("test", 0),
            "标签数": split_result.get("source_label_counts", {}).get("test", 0),
        },
        {
            "源目录": "valid",
            "图片数": split_result.get("source_image_counts", {}).get("valid", 0),
            "标签数": split_result.get("source_label_counts", {}).get("valid", 0),
        },
    ]
    st.dataframe(pd.DataFrame(source_rows), use_container_width=True)

    for line in build_split_result_lines(split_result):
        st.write(line)

    render_issue_expander(
        "查看缺失标签的图片列表",
        split_result.get("missing_labels") or [],
        "未发现缺失标签的图片。",
    )
    render_issue_expander(
        "查看缺失图片的标签列表",
        split_result.get("missing_images") or [],
        "未发现缺失图片的标签。",
    )
    render_issue_expander(
        "查看无法解析的标签列表",
        split_result.get("invalid_label_files") or [],
        "未发现无法解析的标签文件。",
    )
    render_issue_expander(
        "查看多候选标签、无法可靠配对的样本列表",
        split_result.get("ambiguous_matches") or [],
        "未发现多候选标签冲突。",
    )


def render_custom_split_summary(split_result: dict[str, Any]) -> None:
    stats_rows = [
        {"统计项": "原始图片数", "数值": split_result.get("total_images", 0)},
        {"统计项": "原始标签数", "数值": split_result.get("total_labels", 0)},
        {"统计项": "成功配对数", "数值": split_result.get("paired_count", 0)},
        {"统计项": "A train 数", "数值": split_result.get("client_a_train_count", 0)},
        {"统计项": "B train 数", "数值": split_result.get("client_b_train_count", 0)},
        {"统计项": "shared val 数", "数值": split_result.get("shared_val_count", 0)},
        {"统计项": "A quick test 数", "数值": split_result.get("client_a_test_count", 0)},
        {"统计项": "B quick test 数", "数值": split_result.get("client_b_test_count", 0)},
    ]
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

    st.write(f"输出目录：`{split_result.get('output_root', '')}`")
    st.write(f"Client A data.yaml：`{split_result.get('client_a_yaml', '')}`")
    st.write(f"Client B data.yaml：`{split_result.get('client_b_yaml', '')}`")
    st.write(f"split_report.json：`{split_result.get('split_report_file', '')}`")
    st.write(f"详细日志：`{split_result.get('log_file', '')}`")

    if split_result.get("default_class_names_used", False):
        st.warning(split_result.get("class_names_message", "未读取到原始类别定义，已默认使用 sheep 单类别。"))
    else:
        st.success(split_result.get("class_names_message", "已继承原始数据集类别定义。"))

    for line in build_custom_split_result_lines(split_result):
        st.write(line)

    render_issue_expander(
        "查看缺失标签的图片列表",
        split_result.get("missing_label_images") or [],
        "未发现缺失标签的图片。",
    )
    render_issue_expander(
        "查看无对应图片的标签列表",
        split_result.get("orphan_label_files") or [],
        "未发现无对应图片的标签。",
    )
    render_issue_expander(
        "查看无法解析的标签列表",
        split_result.get("invalid_label_files") or [],
        "未发现无法解析的标签文件。",
    )


def render_dataset_helper(path_manager: PathManager) -> None:
    st.header("C. 数据准备助手")
    old_tab, new_tab = st.tabs(["旧规则：400/124 切分", "新规则：500/500/208 自定义切分"])

    with old_tab:
        st.info(
            "当前阶段为了联邦学习功能测试，val 与 test 可以使用同一批样本，"
            "这不是正式实验方案，而是为了快速完成训练与功能验证。"
        )
        st.code("命令行入口：python tools/prepare_dataset.py", language="powershell")
        st.write("固定切分规则：")
        st.write(f"1. 从成功配对样本中固定取 {TRAIN_POOL_SIZE} 个样本作为训练用途。")
        st.write(f"2. 剩余固定 {TEST_POOL_SIZE} 个样本作为测试用途。")
        st.write(f"3. 客户端 A：{CLIENT_TRAIN_SIZE} train + {CLIENT_TEST_SIZE} val + {CLIENT_TEST_SIZE} test。")
        st.write(f"4. 客户端 B：{CLIENT_TRAIN_SIZE} train + {CLIENT_TEST_SIZE} val + {CLIENT_TEST_SIZE} test。")

        raw_dir = st.text_input("原始数据总目录", value=str(path_manager.raw_dataset_dir), key="legacy_raw_dir")
        st.write(
            f"默认扫描子目录：`{Path(raw_dir).resolve() / 'test'}` 和 `{Path(raw_dir).resolve() / 'valid'}`"
        )

        detected_names = load_class_names_from_raw_dataset(Path(raw_dir).resolve()) if Path(raw_dir).exists() else None
        if detected_names:
            st.success(f"检测到原始数据中的类别定义：{', '.join(detected_names)}")
        else:
            st.info("当前未检测到原始数据中的类别定义，切分时会默认使用 sheep 单类别。")

        manual_class_names_text = st.text_input(
            "类别名称（可选，留空则自动检测）",
            value="",
            placeholder="例如：sheep",
            key="legacy_class_names",
        )
        random_seed = st.number_input("随机种子", min_value=1, max_value=999999, value=42, step=1, key="legacy_seed")

        if st.button("按 400 训练 + 剩余测试 自动切分", type="primary", use_container_width=True, key="legacy_split_button"):
            try:
                st.session_state["split_result"] = None
                st.session_state["split_error_message"] = ""
                st.session_state["split_log_path"] = ""

                result = prepare_dataset_with_defaults(
                    raw_dir=raw_dir,
                    seed=int(random_seed),
                    manual_class_names_text=manual_class_names_text,
                    path_manager=path_manager,
                )
                st.session_state["split_result"] = result.to_dict()
                st.session_state["split_log_path"] = result.log_file
                st.success("旧规则切分完成，客户端 A/B 的 train、val、test 和 data.yaml 已生成。")
            except DatasetSplitError as exception:
                st.session_state["split_result"] = exception.details or None
                st.session_state["split_error_message"] = str(exception)
                st.session_state["split_log_path"] = exception.log_path or ""
                st.error(str(exception))
                if exception.log_path:
                    st.write(f"详细切分日志：`{exception.log_path}`")
            except Exception as exception:
                log_path = path_manager.write_error_log("旧规则数据自动切分失败", exception)
                st.session_state["split_result"] = None
                st.session_state["split_error_message"] = str(exception)
                st.session_state["split_log_path"] = str(log_path)
                st.error(f"旧规则数据自动切分失败：{exception}")
                st.write(f"详细错误日志：`{log_path}`")

        split_result = st.session_state.get("split_result")
        split_error_message = st.session_state.get("split_error_message", "")
        if split_error_message:
            st.error(f"当前切分状态：{split_error_message}")
        if split_result:
            render_split_summary(split_result)

    with new_tab:
        st.info(
            "这套新规则会只使用标准 YOLOv8 数据集中的 train/images 和 train/labels，"
            "按固定随机种子拆分成 A train 500、B train 500、shared val 208，"
            "然后再从 A/B train 中各复制 10 对生成 quick test。"
        )
        st.code("命令行入口：python tools/prepare_custom_split.py", language="powershell")
        st.write("新规则说明：")
        st.write(f"1. 先检查并配对标准 YOLOv8 训练样本，要求至少 {CUSTOM_REQUIRED_PAIR_COUNT} 对。")
        st.write(f"2. A train = {CUSTOM_CLIENT_TRAIN_COUNT}。")
        st.write(f"3. B train = {CUSTOM_CLIENT_TRAIN_COUNT}。")
        st.write(f"4. shared val = {CUSTOM_SHARED_VAL_COUNT}。")
        st.write(f"5. A quick test = {CUSTOM_QUICK_TEST_COUNT}，从 A train 中复制，不从 train 移除。")
        st.write(f"6. B quick test = {CUSTOM_QUICK_TEST_COUNT}，从 B train 中复制，不从 train 移除。")

        dataset_dir = st.text_input(
            "标准 YOLOv8 数据集目录",
            value=str(path_manager.standard_yolov8_dataset_dir),
            key="custom_dataset_dir",
        )
        resolved_dataset_dir = Path(dataset_dir).expanduser().resolve()
        st.write(f"默认读取图片目录：`{resolved_dataset_dir / 'train' / 'images'}`")
        st.write(f"默认读取标签目录：`{resolved_dataset_dir / 'train' / 'labels'}`")
        st.write(f"输出目录：`{path_manager.custom_split_dir}`")

        custom_seed = st.number_input(
            "自定义切分随机种子",
            min_value=1,
            max_value=999999,
            value=42,
            step=1,
            key="custom_seed",
        )

        if st.button(
            "按 500/500/208 规则生成双模型训练数据",
            type="primary",
            use_container_width=True,
            key="custom_split_button",
        ):
            try:
                st.session_state["custom_split_result"] = None
                st.session_state["custom_split_error_message"] = ""
                st.session_state["custom_split_log_path"] = ""

                result = prepare_custom_split_with_defaults(
                    dataset_dir=dataset_dir,
                    seed=int(custom_seed),
                    path_manager=path_manager,
                )
                st.session_state["custom_split_result"] = result.to_dict()
                st.session_state["custom_split_log_path"] = result.log_file
                st.success("新规则切分完成，custom_split 目录和两个客户端的 data.yaml 已生成。")
                if result.default_class_names_used:
                    st.warning(result.class_names_message)
                else:
                    st.success(result.class_names_message)
            except DatasetSplitError as exception:
                st.session_state["custom_split_result"] = exception.details or None
                st.session_state["custom_split_error_message"] = str(exception)
                st.session_state["custom_split_log_path"] = exception.log_path or ""
                st.error(str(exception))
                if exception.log_path:
                    st.write(f"详细切分日志：`{exception.log_path}`")
            except Exception as exception:
                log_path = path_manager.write_error_log("标准 YOLOv8 自定义切分失败", exception)
                st.session_state["custom_split_result"] = None
                st.session_state["custom_split_error_message"] = str(exception)
                st.session_state["custom_split_log_path"] = str(log_path)
                st.error(f"标准 YOLOv8 自定义切分失败：{exception}")
                st.write(f"详细错误日志：`{log_path}`")

        custom_split_result = st.session_state.get("custom_split_result")
        custom_split_error_message = st.session_state.get("custom_split_error_message", "")
        if custom_split_error_message:
            st.error(f"当前自定义切分状态：{custom_split_error_message}")
        if custom_split_result:
            render_custom_split_summary(custom_split_result)


def render_training_config(path_manager: PathManager, model_path: Path, env_info: Any) -> dict[str, Any]:
    st.header("D. 训练配置区")

    preferred_result = get_preferred_dataset_result()
    default_client_a_yaml = preferred_result.get("client_a_yaml", str(path_manager.default_client_a_yaml))
    default_client_b_yaml = preferred_result.get("client_b_yaml", str(path_manager.default_client_b_yaml))

    recommended_device = env_info.recommended_device
    batch_default = 16 if env_info.recommend_device_zero else 8
    workers_default = 4 if env_info.recommend_device_zero else 2

    col1, col2 = st.columns(2)
    with col1:
        client_a_yaml = st.text_input("客户端 A data.yaml 路径", value=default_client_a_yaml)
        epochs = st.number_input("epochs", min_value=1, max_value=10000, value=30, step=1)
        imgsz = st.number_input("imgsz", min_value=64, max_value=4096, value=640, step=32)
        batch = st.number_input("batch", min_value=1, max_value=512, value=batch_default, step=1)
        device = st.selectbox(
            "device",
            options=["cpu", "0"],
            index=1 if recommended_device == "0" else 0,
            help="如果页面顶部显示 CUDA 可用，建议优先选择 0 使用 GPU。显存不足时请降低 batch。",
        )
        workers = st.number_input("workers", min_value=0, max_value=32, value=workers_default, step=1)
    with col2:
        client_b_yaml = st.text_input("客户端 B data.yaml 路径", value=default_client_b_yaml)
        patience = st.number_input("patience", min_value=0, max_value=1000, value=20, step=1)
        project = st.text_input("project", value=str(path_manager.runs_dir))
        name = st.text_input("name", value="sheep_yolov8n")
        pretrained = st.checkbox("pretrained", value=True)
        resume = st.checkbox("resume", value=False)

    if device == "0" and env_info.cuda_available:
        st.success(f"当前将优先使用 GPU 训练：{env_info.gpu_name}")
    elif device == "0" and not env_info.cuda_available:
        st.warning("你当前选择了 device=0，但页面顶部显示没有可用 GPU。直接开始训练会失败，请改为 cpu 或先修复 CUDA 环境。")
    else:
        st.info("当前将使用 CPU 训练。")

    if resume:
        st.warning("你已启用 resume。通常建议把基础模型路径改成已有训练输出中的 last.pt 或 best.pt。")

    for label, yaml_path in [("客户端 A", Path(client_a_yaml)), ("客户端 B", Path(client_b_yaml))]:
        if yaml_path.exists():
            try:
                summary = summarize_dataset_yaml(yaml_path.resolve())
                st.write(
                    f"{label} 数据摘要：train={summary['train_count']}，val={summary['val_count']}，test={summary['test_count']}"
                )
            except Exception as exception:
                st.warning(f"{label} data.yaml 已存在，但读取摘要失败：{exception}")
        else:
            st.info(f"{label} data.yaml 当前不存在。")

    return {
        "model_path": str(model_path),
        "client_a_yaml": client_a_yaml,
        "client_b_yaml": client_b_yaml,
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": device,
        "workers": int(workers),
        "patience": int(patience),
        "project": project,
        "name": name,
        "pretrained": pretrained,
        "resume": resume,
    }


def render_federated_helper(path_manager: PathManager) -> dict[str, str]:
    st.header("联邦训练辅助")
    st.write("联邦测试思路说明：")
    st.write("1. 使用同一个基础模型作为初始权重。")
    st.write("2. 将同一个绵羊检测数据集拆成客户端 A / 客户端 B 两份。")
    st.write("3. 分别训练出两个不同权重模型。")
    st.write("4. 训练完成后，把两个模型复制到 models/trained，用于后续联邦聚合测试。")

    col1, col2 = st.columns(2)
    with col1:
        client_a_model_name = st.text_input("客户端 A 最终导出模型名", value="clientA_yolov8n.pt")
    with col2:
        client_b_model_name = st.text_input("客户端 B 最终导出模型名", value="clientB_yolov8n.pt")

    client_a_export = path_manager.trained_model_dir / path_manager.sanitize_model_filename(
        client_a_model_name,
        "clientA_yolov8n.pt",
    )
    client_b_export = path_manager.trained_model_dir / path_manager.sanitize_model_filename(
        client_b_model_name,
        "clientB_yolov8n.pt",
    )

    st.write(f"客户端 A 最终模型绝对路径：`{client_a_export}`")
    st.write(f"客户端 B 最终模型绝对路径：`{client_b_export}`")
    st.write("命令行训练入口示例：`python tools/run_train.py --client a --device 0`")

    if st.button("刷新联邦模型结果", use_container_width=True):
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"A 模型是否存在：`{'是' if client_a_export.exists() else '否'}`")
    with col2:
        st.write(f"B 模型是否存在：`{'是' if client_b_export.exists() else '否'}`")

    return {
        "client_a_model_name": client_a_model_name,
        "client_b_model_name": client_b_model_name,
    }


def run_single_training_job(
    path_manager: PathManager,
    job: dict[str, Any],
    *,
    env_info: Any,
    log_placeholder: Any,
    status_placeholder: Any,
) -> dict[str, Any]:
    validate_job_request(job, runtime_info=env_info)

    job_file = path_manager.build_training_job_file(job["client_key"])
    result_file = path_manager.build_training_result_file(job["client_key"])
    path_manager.write_json(job_file, job)

    runner_path = path_manager.tools_dir / "train_runner.py"
    command = [sys.executable, "-u", str(runner_path), "--job-file", str(job_file), "--result-file", str(result_file)]

    st.session_state["job_status"] = "训练中"
    st.session_state["current_task_name"] = job["task_name"]
    st.session_state["current_output_dir"] = str(Path(job["project"]).resolve())
    status_placeholder.info(
        f"当前训练任务名称：{st.session_state['current_task_name']}\n\n"
        f"训练状态：训练中\n\n"
        f"输出目录：{st.session_state['current_output_dir']}"
    )

    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"

    process = subprocess.Popen(
        command,
        cwd=str(path_manager.root_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creation_flags,
        env=environment,
    )

    parsed_result: dict[str, Any] | None = None
    assert process.stdout is not None

    for raw_line in process.stdout:
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith(TRAINING_STATUS_PREFIX):
            payload = json.loads(line[len(TRAINING_STATUS_PREFIX):])
            st.session_state["last_status_payload"] = payload
            st.session_state["job_status"] = payload.get("status", "训练中")
            status_placeholder.info(
                f"当前训练任务名称：{job['task_name']}\n\n"
                f"训练状态：{payload.get('status', '训练中')}\n\n"
                f"输出目录：{payload.get('output_dir', st.session_state['current_output_dir'])}"
            )
            continue
        if line.startswith(TRAINING_RESULT_PREFIX):
            parsed_result = json.loads(line[len(TRAINING_RESULT_PREFIX):])
            continue
        add_log_line(line)
        log_placeholder.code("\n".join(st.session_state["training_logs"][-200:]), language="text")

    return_code = process.wait()
    if parsed_result is None and result_file.exists():
        parsed_result = path_manager.read_json(result_file, {})

    if not parsed_result:
        raise RuntimeError("训练进程已结束，但未读取到有效结果。请检查 logs 目录中的错误日志。")

    if return_code == 0 and parsed_result.get("success"):
        st.session_state["job_status"] = "成功"
        st.session_state["current_output_dir"] = parsed_result.get("output_dir", "")
        status_placeholder.success(
            f"当前训练任务名称：{job['task_name']}\n\n"
            f"训练状态：成功\n\n"
            f"输出目录：{parsed_result.get('output_dir', '')}"
        )
    else:
        st.session_state["job_status"] = "失败"
        st.session_state["last_error_message"] = parsed_result.get("error_message", "训练失败")
        status_placeholder.error(
            f"当前训练任务名称：{job['task_name']}\n\n"
            f"训练状态：失败\n\n"
            f"输出目录：{parsed_result.get('output_dir', '')}"
        )

    append_training_history(parsed_result)
    latest_results = st.session_state.get("latest_results", [])
    latest_results.insert(0, parsed_result)
    st.session_state["latest_results"] = latest_results[:10]
    return parsed_result


def render_training_execution(
    path_manager: PathManager,
    training_config: dict[str, Any],
    federated_names: dict[str, str],
    env_info: Any,
) -> None:
    st.header("E. 训练执行区")
    training_mode = st.radio(
        "训练方式",
        options=["只训练客户端 A", "只训练客户端 B", "顺序训练 A + B"],
        horizontal=True,
    )

    status_placeholder = st.empty()
    log_placeholder = st.empty()

    current_output_dir = st.session_state.get("current_output_dir", "")
    current_task_name = st.session_state.get("current_task_name", "")
    current_status = st.session_state.get("job_status", "未开始")
    status_placeholder.info(
        f"当前训练任务名称：{current_task_name or '未开始'}\n\n"
        f"训练状态：{current_status}\n\n"
        f"输出目录：{current_output_dir or '未开始'}"
    )

    if st.session_state.get("training_logs"):
        log_placeholder.code("\n".join(st.session_state["training_logs"][-200:]), language="text")
    else:
        log_placeholder.code("训练日志将在这里实时显示。", language="text")

    validation_message = get_selected_dataset_validation_message(path_manager, training_config)
    if validation_message:
        st.error(validation_message)

    if st.button("开始执行训练", type="primary", use_container_width=True):
        if validation_message:
            st.error(validation_message)
            return

        try:
            st.session_state["training_logs"] = []
            selected_jobs: list[dict[str, Any]] = []

            def append_job(client_key: str, data_yaml: str, final_model_name: str) -> None:
                selected_jobs.append(
                    build_training_job(
                        path_manager=path_manager,
                        client_key=client_key,
                        model_path=training_config["model_path"],
                        data_yaml=data_yaml,
                        device=training_config["device"],
                        epochs=training_config["epochs"],
                        imgsz=training_config["imgsz"],
                        batch=training_config["batch"],
                        workers=training_config["workers"],
                        patience=training_config["patience"],
                        project=training_config["project"],
                        name=training_config["name"],
                        pretrained=training_config["pretrained"],
                        resume=training_config["resume"],
                        final_model_name=final_model_name,
                    )
                )

            if training_mode == "只训练客户端 A":
                append_job("client_a", training_config["client_a_yaml"], federated_names["client_a_model_name"])
            elif training_mode == "只训练客户端 B":
                append_job("client_b", training_config["client_b_yaml"], federated_names["client_b_model_name"])
            else:
                append_job("client_a", training_config["client_a_yaml"], federated_names["client_a_model_name"])
                append_job("client_b", training_config["client_b_yaml"], federated_names["client_b_model_name"])

            for job in selected_jobs:
                add_log_line(f"[{datetime.now().strftime('%H:%M:%S')}] 准备执行训练任务：{job['task_name']}")
                add_log_line(
                    f"当前使用设备：{'GPU(0)' if str(job['device']) == '0' else 'CPU'} | batch={job['batch']} | workers={job['workers']}"
                )
                add_log_line(f"当前模型路径：{job['model_path']}")
                add_log_line(f"当前 data.yaml 路径：{job['data_yaml']}")
                log_placeholder.code("\n".join(st.session_state["training_logs"][-200:]), language="text")

                result = run_single_training_job(
                    path_manager,
                    job,
                    env_info=env_info,
                    log_placeholder=log_placeholder,
                    status_placeholder=status_placeholder,
                )
                if result.get("copy_error_message"):
                    st.warning(result["copy_error_message"])
                if not result.get("success"):
                    st.error(f"{job['task_name']} 训练失败：{result.get('error_message', '未知错误')}")
                    break
            else:
                st.success("已按所选方式完成训练任务。")
        except (RuntimeEnvironmentError, FileNotFoundError) as exception:
            st.error(f"训练前校验失败：{exception}")
        except Exception as exception:
            log_path = path_manager.write_error_log("训练执行失败", exception)
            st.error(f"训练执行失败：{exception}")
            st.write(f"详细错误日志：`{log_path}`")
            st.info("如果 GPU 环境暂时不可用，你可以手动把 device 改为 cpu 后重新训练。")


def render_result_viewer(path_manager: PathManager) -> None:
    st.header("F. 训练结果查看区")

    if st.button("刷新训练结果列表", use_container_width=True):
        st.rerun()

    history = load_training_history(limit=10)
    if not history:
        discovered = discover_training_runs(limit=10)
        if discovered:
            st.info("尚未读取到训练历史文件，下面展示从 runs 目录中扫描到的训练目录。")
            st.dataframe(pd.DataFrame(discovered), use_container_width=True)
        else:
            st.info("当前还没有可展示的训练结果。")
        return

    history_rows = [
        {
            "任务名称": item.get("task_name", ""),
            "输出目录": item.get("output_dir", ""),
            "是否成功": "是" if item.get("success") else "否",
            "best.pt 是否存在": "是" if item.get("best_pt") else "否",
            "导出模型": item.get("exported_model_path", ""),
            "训练时间": item.get("timestamp", ""),
        }
        for item in history
    ]
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True)

    selected_index = st.selectbox(
        "选择一条训练记录查看详情",
        options=list(range(len(history))),
        format_func=lambda index: f"{history[index].get('timestamp', '')} | {history[index].get('task_name', '')}",
    )
    selected_record = history[selected_index]
    artifacts = collect_result_artifacts(selected_record.get("output_dir", ""))

    st.write(f"best.pt 路径：`{artifacts['best_pt'] or '未找到'}`")
    st.write(f"last.pt 路径：`{artifacts['last_pt'] or '未找到'}`")
    st.write(f"results.csv 路径：`{artifacts['results_csv'] or '未找到'}`")
    st.write(f"最终导出模型路径：`{selected_record.get('exported_model_path') or '未导出'}`")
    if selected_record.get("copy_error_message"):
        st.warning(selected_record["copy_error_message"])
        if selected_record.get("copy_error_log_path"):
            st.write(f"导出错误日志：`{selected_record['copy_error_log_path']}`")

    if artifacts["results_csv"]:
        try:
            results_df = pd.read_csv(artifacts["results_csv"])
            st.dataframe(results_df.tail(10), use_container_width=True)
        except Exception as exception:
            st.warning(f"results.csv 存在，但读取失败：{exception}")

    for image_name in RESULT_IMAGE_NAMES:
        image_path = artifacts["images"].get(image_name, "")
        st.subheader(image_name)
        if image_path:
            st.image(image_path, caption=image_name, use_container_width=True)
        else:
            st.info(f"当前结果目录下未生成该图片：{image_name}")


def main() -> None:
    st.set_page_config(page_title="空中绵羊检测模型可视化训练工具", layout="wide")
    st.title("空中绵羊检测模型可视化训练工具")
    st.caption("Windows + PyCharm + Conda + Streamlit + YOLO 训练助手")

    path_manager = PathManager()
    initialize_state(path_manager)

    render_quick_start(path_manager)
    env_info = render_environment_status()
    render_directory_overview(path_manager)
    model_path = render_model_management(path_manager)
    render_dataset_helper(path_manager)
    training_config = render_training_config(path_manager, model_path, env_info)
    federated_names = render_federated_helper(path_manager)
    render_training_execution(path_manager, training_config, federated_names, env_info)
    render_result_viewer(path_manager)


if __name__ == "__main__":
    main()
