from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from dataset_splitter import CLIENT_TEST_SIZE, CLIENT_TRAIN_SIZE, summarize_dataset_yaml
from path_manager import PathManager
from result_parser import collect_result_artifacts
from runtime_utils import (
    RuntimeEnvironmentError,
    RuntimeEnvironmentInfo,
    describe_device,
    detect_runtime_environment,
    validate_device_choice,
)


TRAINING_RESULT_PREFIX = "__TRAINING_RESULT__="
TRAINING_STATUS_PREFIX = "__TRAINING_STATUS__="


class TrainingJobError(Exception):
    pass


def emit_status(status: str, message: str, **extra: Any) -> None:
    payload = {"status": status, "message": message, **extra}
    print(f"{TRAINING_STATUS_PREFIX}{json.dumps(payload, ensure_ascii=False)}", flush=True)


def normalize_client_key(client_key: str) -> str:
    normalized = str(client_key).strip().lower()
    mapping = {
        "a": "client_a",
        "client_a": "client_a",
        "client-a": "client_a",
        "b": "client_b",
        "client_b": "client_b",
        "client-b": "client_b",
    }
    if normalized not in mapping:
        raise TrainingJobError("客户端参数无效，只支持 a / b / client_a / client_b。")
    return mapping[normalized]


def get_client_label(client_key: str) -> str:
    normalized = normalize_client_key(client_key)
    return "客户端 A" if normalized == "client_a" else "客户端 B"


def get_client_yaml_path(path_manager: PathManager, client_key: str) -> Path:
    normalized = normalize_client_key(client_key)
    return path_manager.default_client_a_yaml if normalized == "client_a" else path_manager.default_client_b_yaml


def build_training_job(
    *,
    path_manager: PathManager,
    client_key: str,
    model_path: str | Path,
    data_yaml: str | Path,
    device: str,
    epochs: int,
    imgsz: int,
    batch: int,
    workers: int,
    patience: int,
    project: str | Path,
    name: str,
    pretrained: bool,
    resume: bool,
    final_model_name: str | None = None,
) -> dict[str, Any]:
    normalized_client_key = normalize_client_key(client_key)
    client_label = get_client_label(normalized_client_key)
    run_name = f"{name}_{normalized_client_key}"
    model_path_resolved = Path(model_path).resolve()
    fallback_file_name = f"{'clientA' if normalized_client_key == 'client_a' else 'clientB'}_{model_path_resolved.stem}.pt"
    sanitized_model_name = path_manager.sanitize_model_filename(final_model_name or "", fallback_file_name)

    return {
        "root_dir": str(path_manager.root_dir),
        "client_key": normalized_client_key,
        "client_label": client_label,
        "task_name": f"{client_label} - {run_name}",
        "run_name": run_name,
        "base_name": name,
        "model_path": str(Path(model_path).resolve()),
        "data_yaml": str(Path(data_yaml).resolve()),
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "device": str(device),
        "workers": int(workers),
        "patience": int(patience),
        "project": str(Path(project).resolve()),
        "pretrained": bool(pretrained),
        "resume": bool(resume),
        "final_model_name": sanitized_model_name,
    }


def load_job(job_file: Path) -> dict[str, Any]:
    if not job_file.exists():
        raise TrainingJobError(f"训练任务文件不存在：{job_file}")
    with job_file.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_summary(
    job: dict[str, Any],
    *,
    success: bool,
    output_dir: str,
    exported_model_path: str = "",
    error_message: str = "",
    error_log_path: str = "",
    copy_error_message: str = "",
    copy_error_log_path: str = "",
    runtime_info: RuntimeEnvironmentInfo | None = None,
) -> dict[str, Any]:
    artifacts = collect_result_artifacts(output_dir)
    return {
        "task_name": job.get("task_name", ""),
        "client_key": job.get("client_key", ""),
        "client_label": job.get("client_label", ""),
        "run_name": job.get("run_name", ""),
        "output_dir": artifacts["output_dir"] or output_dir,
        "success": success,
        "best_pt": artifacts["best_pt"],
        "last_pt": artifacts["last_pt"],
        "results_csv": artifacts["results_csv"],
        "images": artifacts["images"],
        "exported_model_path": exported_model_path,
        "final_model_name": job.get("final_model_name", ""),
        "error_message": error_message,
        "error_log_path": error_log_path,
        "copy_error_message": copy_error_message,
        "copy_error_log_path": copy_error_log_path,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": job.get("model_path", ""),
        "data_yaml": job.get("data_yaml", ""),
        "project": job.get("project", ""),
        "base_name": job.get("base_name", ""),
        "requested_device": job.get("device", ""),
        "batch": job.get("batch", ""),
        "workers": job.get("workers", ""),
        "runtime_torch_version": runtime_info.torch_version if runtime_info else "",
        "runtime_cuda_available": runtime_info.cuda_available if runtime_info else False,
        "runtime_gpu_name": runtime_info.gpu_name if runtime_info else "",
    }


def export_best_model(best_pt: str, target_dir: Path, final_model_name: str) -> str:
    if not best_pt:
        return ""
    source_path = Path(best_pt).resolve()
    if not source_path.exists():
        return ""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / final_model_name
    shutil.copy2(source_path, target_path)
    return str(target_path.resolve())


def translate_training_exception(
    exception: Exception,
    *,
    requested_device: str,
    env_info: RuntimeEnvironmentInfo,
) -> str:
    raw_message = str(exception)
    normalized = raw_message.lower()

    if requested_device == "0":
        if "out of memory" in normalized:
            return (
                "GPU 训练失败：显存不足。请把 batch 调小一些，例如从 16 降到 8，"
                "或者改用更小的模型后再试。"
            )
        if any(keyword in normalized for keyword in ["cuda", "cudnn", "cublas", "device-side assert"]):
            return (
                "GPU 训练失败：当前 CUDA 或显卡环境可能与 PyTorch / Ultralytics 不兼容。"
                f" 原始错误：{raw_message}。"
                " 你可以检查 CUDA 版 PyTorch 是否安装正确，或者手动改为 device=cpu 后重新训练。"
            )

    return f"训练失败：{raw_message}"


def validate_job_request(
    job: dict[str, Any],
    *,
    runtime_info: RuntimeEnvironmentInfo | None = None,
) -> tuple[Path, Path, PathManager, RuntimeEnvironmentInfo]:
    path_manager = PathManager(job.get("root_dir"))
    path_manager.ensure_project_structure()
    runtime_info = runtime_info or detect_runtime_environment()

    model_path = Path(job["model_path"]).resolve()
    data_yaml = Path(job["data_yaml"]).resolve()
    project_dir = Path(job["project"]).resolve()

    if not model_path.exists():
        raise TrainingJobError(f"基础模型文件不存在：{model_path}")
    if not data_yaml.exists():
        raise TrainingJobError(f"data.yaml 文件不存在：{data_yaml}")

    project_dir.mkdir(parents=True, exist_ok=True)

    try:
        validate_device_choice(str(job["device"]), runtime_info)
    except RuntimeEnvironmentError as exception:
        raise TrainingJobError(str(exception)) from exception

    default_client_yamls = {
        path_manager.default_client_a_yaml.resolve(),
        path_manager.default_client_b_yaml.resolve(),
    }
    if data_yaml in default_client_yamls:
        summary = summarize_dataset_yaml(data_yaml)
        if (
            summary["train_count"] != CLIENT_TRAIN_SIZE
            or summary["val_count"] != CLIENT_TEST_SIZE
            or summary["test_count"] != CLIENT_TEST_SIZE
        ):
            raise TrainingJobError(
                "当前客户端数据目录未完成固定切分，无法直接训练。"
                f" 预期数量为 train={CLIENT_TRAIN_SIZE}、val={CLIENT_TEST_SIZE}、test={CLIENT_TEST_SIZE}，"
                f" 实际为 train={summary['train_count']}、val={summary['val_count']}、test={summary['test_count']}。"
                " 请先重新执行数据切分。"
            )

    return model_path, data_yaml, path_manager, runtime_info


def run_training_job(
    job: dict[str, Any],
    *,
    runtime_info: RuntimeEnvironmentInfo | None = None,
) -> dict[str, Any]:
    model_path, data_yaml, path_manager, runtime_info = validate_job_request(
        job,
        runtime_info=runtime_info,
    )

    try:
        from ultralytics import YOLO
    except ImportError as exception:
        raise TrainingJobError(
            "当前环境未安装 ultralytics，请先执行 pip install -r requirements.txt。"
        ) from exception

    project_dir = Path(job["project"]).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    requested_device = str(job["device"])
    device_description = describe_device(requested_device, runtime_info)

    emit_status(
        "训练中",
        f"开始训练 {job['task_name']}",
        task_name=job["task_name"],
        output_dir=str(project_dir),
        device=device_description,
    )
    print(f"训练任务：{job['task_name']}", flush=True)
    print(f"当前使用设备：{device_description}", flush=True)
    print(f"当前 batch：{job['batch']}", flush=True)
    print(f"当前 workers：{job['workers']}", flush=True)
    print(f"当前模型路径：{model_path}", flush=True)
    print(f"当前 data.yaml 路径：{data_yaml}", flush=True)
    print(f"输出目录 project：{project_dir}", flush=True)
    print(f"运行名称 name：{job['run_name']}", flush=True)

    model = YOLO(str(model_path))
    try:
        model.train(
            data=str(data_yaml),
            epochs=int(job["epochs"]),
            imgsz=int(job["imgsz"]),
            batch=int(job["batch"]),
            device=requested_device,
            workers=int(job["workers"]),
            patience=int(job["patience"]),
            project=str(project_dir),
            name=str(job["run_name"]),
            pretrained=bool(job["pretrained"]),
            resume=bool(job["resume"]),
            exist_ok=False,
            verbose=True,
            save=True,
            plots=True,
        )
    except Exception as exception:
        raise TrainingJobError(
            translate_training_exception(
                exception,
                requested_device=requested_device,
                env_info=runtime_info,
            )
        ) from exception

    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", project_dir / str(job["run_name"]))
    output_dir = str(Path(save_dir).resolve())

    summary = build_summary(job, success=True, output_dir=output_dir, runtime_info=runtime_info)
    summary["final_model_name"] = path_manager.sanitize_model_filename(
        job.get("final_model_name", ""),
        f"{job.get('client_key', 'client')}_{model_path.stem}.pt",
    )

    if summary["best_pt"]:
        try:
            summary["exported_model_path"] = export_best_model(
                summary["best_pt"],
                path_manager.trained_model_dir,
                summary["final_model_name"],
            )
        except Exception as exception:
            copy_error_log = path_manager.write_error_log("导出最终模型失败", exception)
            summary["copy_error_message"] = (
                f"训练已完成，但复制 best.pt 到 models/trained 失败：{exception}"
            )
            summary["copy_error_log_path"] = str(copy_error_log)

    emit_status(
        "成功",
        f"训练完成：{job['task_name']}",
        output_dir=summary["output_dir"],
        device=device_description,
    )
    print(f"训练完成，输出目录：{summary['output_dir']}", flush=True)
    if summary["exported_model_path"]:
        print(f"最终模型已导出：{summary['exported_model_path']}", flush=True)
    elif summary["copy_error_message"]:
        print(summary["copy_error_message"], flush=True)
        print(f"导出错误日志：{summary['copy_error_log_path']}", flush=True)
    else:
        print("训练完成，但未找到 best.pt，因此未导出最终模型。", flush=True)

    return summary


def write_result_file(result_file: Path, result: dict[str, Any]) -> None:
    result_file.parent.mkdir(parents=True, exist_ok=True)
    with result_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="YOLO 训练执行器")
    parser.add_argument("--job-file", required=True, help="训练任务配置 JSON 路径")
    parser.add_argument("--result-file", required=True, help="训练结果 JSON 路径")
    args = parser.parse_args()

    job_file = Path(args.job_file).resolve()
    result_file = Path(args.result_file).resolve()

    try:
        job = load_job(job_file)
        runtime_info = detect_runtime_environment()
        result = run_training_job(job, runtime_info=runtime_info)
        write_result_file(result_file, result)
        print(f"{TRAINING_RESULT_PREFIX}{json.dumps(result, ensure_ascii=False)}", flush=True)
        return 0
    except Exception as exception:
        path_manager = PathManager()
        error_log = path_manager.write_error_log("YOLO 训练失败", exception, extra=f"任务文件：{job_file}")

        job: dict[str, Any] = {}
        if job_file.exists():
            try:
                job = load_job(job_file)
            except Exception:
                job = {}

        runtime_info = detect_runtime_environment()
        result = build_summary(
            job,
            success=False,
            output_dir=job.get("project", ""),
            error_message=str(exception),
            error_log_path=str(error_log),
            runtime_info=runtime_info,
        )
        write_result_file(result_file, result)

        emit_status("失败", f"训练失败：{exception}", error_log_path=str(error_log))
        print(f"训练失败：{exception}", flush=True)
        print(f"详细错误日志：{error_log}", flush=True)
        print("如果你当前想继续跑通流程，请在页面或命令行中手动把 device 改为 cpu 后重试。", flush=True)
        print(f"{TRAINING_RESULT_PREFIX}{json.dumps(result, ensure_ascii=False)}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
