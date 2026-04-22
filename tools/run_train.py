from __future__ import annotations

import argparse
import sys
from pathlib import Path

from path_manager import PathManager
from result_parser import append_training_history
from runtime_utils import build_runtime_lines, detect_runtime_environment
from train_runner import build_summary, build_training_job, get_client_label, get_client_yaml_path, run_training_job


def main() -> int:
    parser = argparse.ArgumentParser(description="命令行训练客户端 A 或 B")
    parser.add_argument("--client", required=True, choices=["a", "b"], help="选择训练客户端：a 或 b")
    parser.add_argument("--model", default="", help="基础模型路径，默认使用 models\\base\\yolov8n.pt")
    parser.add_argument("--device", default="", help="训练设备，支持 cpu 或 0。默认按环境自动推荐。")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数，默认 30")
    parser.add_argument("--imgsz", type=int, default=640, help="图片尺寸，默认 640")
    parser.add_argument("--batch", type=int, default=0, help="batch，默认 GPU 用 16，CPU 用 8")
    parser.add_argument("--workers", type=int, default=-1, help="workers，默认 GPU 用 4，CPU 用 2")
    parser.add_argument("--patience", type=int, default=20, help="patience，默认 20")
    parser.add_argument("--project", default="", help="训练输出目录，默认使用 runs")
    parser.add_argument("--name", default="sheep_yolov8n_cli", help="训练名称前缀")
    parser.add_argument("--pretrained", action="store_true", default=True, help="启用 pretrained，默认开启")
    parser.add_argument("--resume", action="store_true", help="是否从已有训练继续")
    parser.add_argument("--final-model-name", default="", help="最终导出模型名，可选")
    args = parser.parse_args()

    path_manager = PathManager()
    path_manager.ensure_project_structure()
    env_info = detect_runtime_environment()

    print("当前运行环境：")
    for line in build_runtime_lines(env_info):
        print(line)

    client_key = "client_a" if args.client == "a" else "client_b"
    model_path = Path(args.model).resolve() if args.model else path_manager.default_base_model_path.resolve()
    data_yaml = get_client_yaml_path(path_manager, client_key).resolve()
    device = args.device or env_info.recommended_device
    batch = args.batch if args.batch > 0 else (16 if env_info.recommend_device_zero else 8)
    workers = args.workers if args.workers >= 0 else (4 if env_info.recommend_device_zero else 2)
    project = Path(args.project).resolve() if args.project else path_manager.runs_dir.resolve()

    print(f"目标客户端：{get_client_label(client_key)}")
    print(f"基础模型路径：{model_path}")
    print(f"data.yaml 路径：{data_yaml}")
    print(f"训练 device：{device}")
    print(f"训练 batch：{batch}")
    print(f"训练 workers：{workers}")

    job = build_training_job(
        path_manager=path_manager,
        client_key=client_key,
        model_path=model_path,
        data_yaml=data_yaml,
        device=device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        workers=workers,
        patience=args.patience,
        project=project,
        name=args.name,
        pretrained=args.pretrained,
        resume=args.resume,
        final_model_name=args.final_model_name or None,
    )

    try:
        result = run_training_job(job, runtime_info=env_info)
        append_training_history(result)
        print("训练完成。")
        if result.get("exported_model_path"):
            print(f"最终模型：{result['exported_model_path']}")
        return 0
    except Exception as exception:
        log_path = path_manager.write_error_log("命令行训练失败", exception)
        result = build_summary(
            job,
            success=False,
            output_dir=str(project),
            error_message=str(exception),
            error_log_path=str(log_path),
            runtime_info=env_info,
        )
        append_training_history(result)
        print(f"训练失败：{exception}")
        print(f"详细错误日志：{log_path}")
        print("如果 GPU 环境暂时不可用，请手动改用 --device cpu 后重试。")
        return 1


if __name__ == "__main__":
    sys.exit(main())
