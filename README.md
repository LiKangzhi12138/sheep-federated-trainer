# sheep-federated-trainer

一个面向 Windows 本地环境的 YOLO 训练与数据准备工具集，主要用于“空中绵羊检测”数据集的快速拆分、可视化训练和联邦学习流程验证。

这个项目不是为了追求科研级指标，而是为了更快地完成下面这些事情：

- 把已有 YOLO 数据集整理成可训练结构
- 基于同一个基础模型，训练出客户端 A / 客户端 B 两个不同权重
- 通过中文可视化界面观察训练过程和结果
- 为后续联邦学习聚合测试准备好可直接使用的模型文件

## 项目背景

这个仓库围绕一个很明确的目标搭建：

1. 在 Windows + Conda + PyCharm 环境下，尽量少折腾环境。
2. 用 Streamlit 提供中文界面，把数据准备、训练配置、训练执行、结果查看放到一个主入口里。
3. 支持“同一基础模型 + 两份不同数据子集”这一联邦学习测试场景。
4. 保留多套数据切分逻辑，兼容早期原始目录和标准 YOLOv8 数据集目录。

目前项目同时保留两套数据准备方案：

- 旧规则切分
  适用于 `datasets/sheep_raw/test` + `datasets/sheep_raw/valid` 这类早期目录结构。
- 新规则切分
  适用于标准 YOLOv8 数据集 `datasets/sheep_raw/aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8`，按 `500 / 500 / 208` 规则生成双模型训练数据。

## 主要功能

- 中文 Streamlit 可视化训练工具
- YOLO 基础模型选择与路径校验
- 旧规则数据切分入口
- 新规则标准 YOLOv8 数据切分入口
- GPU / CPU 训练设备状态展示
- 命令行训练入口
- 训练日志、结果图、权重文件查看
- 为联邦学习测试导出 A / B 两个最终模型

## 使用说明

### 1. 环境要求

- 操作系统：Windows
- Python：3.10
- 虚拟环境：Conda
- IDE：PyCharm

建议环境名：

```powershell
conda activate sheep-trainer
```

### 2. 安装依赖

在项目根目录执行：

```powershell
pip install -r requirements.txt
```

如果你要使用 GPU，请确保当前 Conda 环境中安装的是支持 CUDA 的 PyTorch。

### 3. 数据切分入口

旧规则切分：

```powershell
python tools/prepare_dataset.py
```

新规则切分：

```powershell
python tools/prepare_custom_split.py
```

### 4. 启动可视化工具

```powershell
streamlit run tools/yolo_trainer_app.py
```

### 5. 命令行训练

训练客户端 A：

```powershell
python tools/run_train.py --client a --device 0
```

训练客户端 B：

```powershell
python tools/run_train.py --client b --device 0
```

如果当前没有可用 GPU，可以改成：

```powershell
python tools/run_train.py --client a --device cpu
```

## 文件结构

当前项目的大致结构如下：

```text
sheep-federated-trainer/
├─ datasets/
│  ├─ sheep_raw/                  # 原始数据总目录
│  ├─ sheep_client_a/             # 旧规则切分后的客户端 A 数据
│  ├─ sheep_client_b/             # 旧规则切分后的客户端 B 数据
│  └─ custom_split/               # 新规则切分后的标准化输出
├─ exports/                       # 预留导出目录
├─ logs/                          # 错误日志、切分日志、训练历史
├─ models/
│  ├─ base/                       # 基础模型目录，例如 yolov8n.pt
│  └─ trained/                    # 最终导出的客户端模型
├─ runs/                          # Ultralytics 训练输出目录
├─ tools/
│  ├─ yolo_trainer_app.py         # Streamlit 主入口
│  ├─ prepare_dataset.py          # 旧规则切分命令行入口
│  ├─ prepare_custom_split.py     # 新规则切分命令行入口
│  ├─ run_train.py                # 命令行训练入口
│  ├─ train_runner.py             # 训练执行器
│  ├─ dataset_splitter.py         # 旧规则切分底层逻辑
│  ├─ path_manager.py             # 路径与项目目录管理
│  ├─ result_parser.py            # 训练结果解析
│  └─ runtime_utils.py            # 运行环境与 GPU 检测
├─ README.md                      # 项目总览
├─ README_YOLO_SHEEP_TRAINER.md   # 更详细的操作手册
└─ requirements.txt               # Python 依赖
```

## 关键文件说明

### `tools/yolo_trainer_app.py`

这是项目的主入口。启动后可以在页面中完成：

- 目录检查
- 模型路径选择
- 数据切分
- 训练参数配置
- 训练执行
- 结果查看

### `tools/prepare_custom_split.py`

这是标准 YOLOv8 数据集的新切分脚本。它会从标准数据集的 `train/images` 和 `train/labels` 中：

- 扫描图片和标签
- 做一一配对检查
- 按固定随机种子切成 A / B / shared_val
- 再从 A / B train 中各复制 10 对生成 quick test
- 输出 `split_report.json`

### `tools/run_train.py`

这是不依赖 Streamlit 的训练入口，适合直接在终端中训练客户端 A 或 B。

### `README_YOLO_SHEEP_TRAINER.md`

这是更详细的使用手册，里面有更完整的：

- 环境搭建说明
- 数据目录说明
- 旧规则与新规则切分说明
- GPU 使用说明
- 常见问题排查

## 推荐阅读顺序

如果你是第一次接触这个项目，建议按这个顺序：

1. 先看本 README，了解项目目标和整体结构。
2. 再看 `README_YOLO_SHEEP_TRAINER.md`，按步骤配置环境和运行。
3. 先执行一次数据切分。
4. 再启动 `streamlit run tools/yolo_trainer_app.py` 进行可视化训练。

## 适用场景

这个项目比较适合下面这些场景：

- 想快速验证 YOLO 训练流程是否能跑通
- 想准备两份不同客户端模型，做联邦学习聚合测试
- 想在 Windows 本地环境下完成可视化训练
- 想把数据准备逻辑和训练逻辑集中到一个项目里维护

如果你后续还想把 `README.md` 再继续细化成“开发者版总览”，我也可以顺手帮你补一个“模块关系说明”和“典型工作流”章节。  
