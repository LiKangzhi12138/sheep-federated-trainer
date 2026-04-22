from __future__ import annotations

import os
import sys
from dataclasses import dataclass


class RuntimeEnvironmentError(Exception):
    pass


@dataclass
class RuntimeEnvironmentInfo:
    python_version: str
    torch_installed: bool
    torch_version: str
    cuda_available: bool
    cuda_version: str
    gpu_name: str
    gpu_count: int
    recommended_device: str
    recommend_device_zero: bool
    conda_env_name: str
    torch_import_error: str = ""


def detect_runtime_environment() -> RuntimeEnvironmentInfo:
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    conda_env_name = os.getenv("CONDA_DEFAULT_ENV", "未检测到")

    try:
        import torch
    except Exception as exception:
        return RuntimeEnvironmentInfo(
            python_version=python_version,
            torch_installed=False,
            torch_version="未安装或导入失败",
            cuda_available=False,
            cuda_version="不可用",
            gpu_name="未检测到",
            gpu_count=0,
            recommended_device="cpu",
            recommend_device_zero=False,
            conda_env_name=conda_env_name,
            torch_import_error=str(exception),
        )

    cuda_available = bool(torch.cuda.is_available())
    cuda_version = torch.version.cuda or "未检测到"
    gpu_count = int(torch.cuda.device_count()) if cuda_available else 0

    gpu_name = "未检测到"
    if cuda_available:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception as exception:
            gpu_name = f"读取 GPU 名称失败：{exception}"

    recommended_device = "0" if cuda_available else "cpu"

    return RuntimeEnvironmentInfo(
        python_version=python_version,
        torch_installed=True,
        torch_version=str(torch.__version__),
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        recommended_device=recommended_device,
        recommend_device_zero=cuda_available,
        conda_env_name=conda_env_name,
        torch_import_error="",
    )


def validate_device_choice(device: str, env_info: RuntimeEnvironmentInfo) -> str:
    normalized = str(device).strip().lower()
    if normalized not in {"cpu", "0"}:
        raise RuntimeEnvironmentError("当前只支持 device=cpu 或 device=0。")

    if normalized == "0":
        if not env_info.torch_installed:
            raise RuntimeEnvironmentError(
                "你选择了 device=0，但当前环境未能成功导入 torch。请先在 sheep-trainer 环境中安装支持 CUDA 的 PyTorch，或者改用 cpu。"
            )
        if not env_info.cuda_available:
            raise RuntimeEnvironmentError(
                "你选择了 device=0，但当前环境没有检测到可用 GPU。请确认已安装支持 CUDA 的 PyTorch，或者手动改为 cpu。"
            )

    return normalized


def describe_device(device: str, env_info: RuntimeEnvironmentInfo) -> str:
    normalized = validate_device_choice(device, env_info)
    if normalized == "0":
        gpu_name = env_info.gpu_name or "未知 GPU"
        return f"GPU(0) - {gpu_name}"
    return "CPU"


def build_runtime_lines(env_info: RuntimeEnvironmentInfo) -> list[str]:
    lines = [
        f"Python 版本：{env_info.python_version}",
        f"Conda 环境：{env_info.conda_env_name}",
        f"torch 版本：{env_info.torch_version}",
        f"CUDA 是否可用：{'是' if env_info.cuda_available else '否'}",
        f"CUDA 版本：{env_info.cuda_version}",
        f"GPU 名称：{env_info.gpu_name}",
        f"推荐 device 值：{env_info.recommended_device}",
        f"是否建议使用 device=0：{'是' if env_info.recommend_device_zero else '否'}",
    ]
    if env_info.torch_import_error:
        lines.append(f"torch 导入信息：{env_info.torch_import_error}")
    return lines
