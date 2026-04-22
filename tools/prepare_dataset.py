from __future__ import annotations

import argparse
import sys

from dataset_splitter import DatasetSplitError, build_split_result_lines, prepare_dataset_with_defaults
from path_manager import PathManager


def main() -> int:
    parser = argparse.ArgumentParser(description="按 400 训练 + 剩余测试 自动切分绵羊数据集")
    parser.add_argument("--raw-dir", default="", help="原始数据总目录，默认使用 datasets\\sheep_raw")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--class-names", default="", help="手动指定类别名称，多个类别用逗号分隔")
    args = parser.parse_args()

    path_manager = PathManager()
    path_manager.ensure_project_structure()

    try:
        result = prepare_dataset_with_defaults(
            raw_dir=args.raw_dir or None,
            seed=args.seed,
            manual_class_names_text=args.class_names or None,
            path_manager=path_manager,
        )
        for line in build_split_result_lines(result):
            print(line)
        return 0
    except DatasetSplitError as exception:
        print(f"数据切分失败：{exception}")
        if exception.details:
            for line in build_split_result_lines(exception.details):
                print(line)
        if exception.log_path:
            print(f"详细切分日志：{exception.log_path}")
        return 1
    except Exception as exception:
        log_path = path_manager.write_error_log("命令行数据切分失败", exception)
        print(f"数据切分失败：{exception}")
        print(f"详细错误日志：{log_path}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
