# 空中绵羊检测模型可视化训练工具

这个项目用于在 Windows + PyCharm + Conda 环境下，通过中文可视化页面或命令行完成 YOLO 模型训练，并把同一个绵羊检测数据集拆成两份不同客户端数据，方便后续做联邦学习功能测试。

当前项目同时保留两套数据准备逻辑：

1. 旧规则切分
   适合早期 `sheep_raw\test` + `sheep_raw\valid` 的 400/124 固定规则。
2. 新规则切分
   适合已经下载好的标准 YOLOv8 数据集 `aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8`，按 500/500/208 规则生成双模型训练数据。

## 快速开始

### 1. 激活 Conda 环境

如果你已经有环境 `sheep-trainer`，直接激活：

```powershell
conda activate sheep-trainer
```

如果你还没有环境，可以先创建：

```powershell
conda create -n sheep-trainer python=3.10 -y
conda activate sheep-trainer
```

### 2. 安装依赖

切换到项目根目录：

```powershell
cd D:\workspace\sheep-federated-trainer
```

安装依赖：

```powershell
pip install -r requirements.txt
```

说明：

- `requirements.txt` 不强制写死 `torch`
- 如果你已经在 `sheep-trainer` 里安装好了支持 GPU 的 PyTorch，可以直接复用
- 如果页面顶部提示 `torch` 导入失败或 CUDA 不可用，请先检查你的 PyTorch 安装

### 3. 在 PyCharm 中选择解释器

1. 打开项目 `D:\workspace\sheep-federated-trainer`
2. 进入 `File -> Settings -> Project -> Python Interpreter`
3. 点击右上角齿轮，选择 `Add Interpreter`
4. 选择 `Conda Environment`
5. 选择 `Existing environment`
6. 选中 `sheep-trainer` 对应的 `python.exe`
7. 保存即可

### 4. 三个常用入口

数据切分入口：

```powershell
python tools/prepare_dataset.py
python tools/prepare_custom_split.py
```

可视化训练入口：

```powershell
streamlit run tools/yolo_trainer_app.py
```

命令行训练入口：

```powershell
python tools/run_train.py --client a --device 0
python tools/run_train.py --client b --device 0
```

## 项目目录说明

固定根目录：

`D:\workspace\sheep-federated-trainer`

主要目录用途：

- `models\base`
  放置基础模型，例如 `yolov8n.pt`
- `models\trained`
  保存训练完成后导出的最终模型
- `datasets\sheep_raw`
  原始数据总目录
- `datasets\sheep_client_a`
  旧规则切分后的客户端 A 数据
- `datasets\sheep_client_b`
  旧规则切分后的客户端 B 数据
- `datasets\custom_split`
  新规则切分后的标准化输出目录
- `runs`
  Ultralytics 训练输出目录
- `logs`
  保存错误日志、切分日志、训练历史
- `tools`
  Streamlit 页面和辅助脚本

## 基础模型放置位置

推荐放置到：

`D:\workspace\sheep-federated-trainer\models\base\yolov8n.pt`

训练完成后，最终模型会复制到：

`D:\workspace\sheep-federated-trainer\models\trained`

## 原始数据应该放在哪里

### 旧规则原始目录

旧规则脚本和页面按钮默认读取：

- `D:\workspace\sheep-federated-trainer\datasets\sheep_raw\test`
- `D:\workspace\sheep-federated-trainer\datasets\sheep_raw\valid`

### 新规则原始目录

新规则脚本和页面按钮默认读取标准 YOLOv8 数据集目录：

`D:\workspace\sheep-federated-trainer\datasets\sheep_raw\aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8`

其中重点输入位置是：

- `train\images`
- `train\labels`
- `data.yaml`

## 旧规则切分说明

旧规则会把 `sheep_raw\test` 和 `sheep_raw\valid` 中成功配对的样本合并后，按固定规则切成：

- 400 个训练用途样本
- 124 个测试用途样本

最终生成：

- 客户端 A：200 train + 62 val + 62 test
- 客户端 B：200 train + 62 val + 62 test

### 为什么 val 和 test 会是同一批副本

当前阶段为了联邦学习功能测试，val 与 test 可以使用同一批样本，这不是正式实验方案，而是为了快速完成训练与功能验证。

也就是说：

- A 的 62 个 test，会复制一份到 A 的 val
- B 的 62 个 test，会复制一份到 B 的 val

## 新规则切分说明

这次新增的是标准 YOLOv8 数据集专用切分逻辑，目标目录是：

`D:\workspace\sheep-federated-trainer\datasets\custom_split`

### 输入数据来源

脚本只读取标准数据集中的：

- `train\images`
- `train\labels`

### 固定规则

先对训练样本做配对检查，然后用固定随机种子打乱，按下面规则切分：

- 模型 A 训练集：500 对
- 模型 B 训练集：500 对
- 公共验证集 `shared_val`：208 对

然后再额外复制：

- 从 A 的 500 个 train 中随机复制 10 对，生成 `client_a\test`
- 从 B 的 500 个 train 中随机复制 10 对，生成 `client_b\test`

请注意：

- quick test 是复制，不会从 train 中移除
- 所以 A train 仍然是 500
- B train 仍然是 500
- shared val 仍然是 208

### quick test 的用途

`client_a\test` 和 `client_b\test` 当前主要用于流程验证和工具联调，不是严格意义上的独立测试集。

## 新规则输出目录结构

切分完成后会得到：

```text
datasets/custom_split/
├─ client_a/
│  ├─ train/
│  │  ├─ images/
│  │  └─ labels/
│  ├─ test/
│  │  ├─ images/
│  │  └─ labels/
│  └─ data.yaml
├─ client_b/
│  ├─ train/
│  │  ├─ images/
│  │  └─ labels/
│  ├─ test/
│  │  ├─ images/
│  │  └─ labels/
│  └─ data.yaml
├─ shared_val/
│  ├─ images/
│  └─ labels/
└─ split_report.json
```

## data.yaml 生成逻辑

新规则会自动生成：

- `D:\workspace\sheep-federated-trainer\datasets\custom_split\client_a\data.yaml`
- `D:\workspace\sheep-federated-trainer\datasets\custom_split\client_b\data.yaml`

其中：

- `train` 指向各自的 `train/images`
- `val` 指向公共 `shared_val/images`
- `test` 指向各自的 `test/images`

类别定义优先从原始标准数据集的 `data.yaml` 继承：

- `nc`
- `names`

如果原始 `data.yaml` 不存在或读取失败，则自动回退为：

```yaml
nc: 1
names:
  - sheep
```

页面中也会提示：

`未读取到原始类别定义，已默认使用 sheep 单类别。`

## 数据切分怎么运行

### 方式一：在 Streamlit 页面中点击按钮

启动页面：

```powershell
streamlit run tools/yolo_trainer_app.py
```

页面中的两个按钮分别对应两套逻辑：

- 旧规则按钮：`按 400 训练 + 剩余测试 自动切分`
- 新规则按钮：`按 500/500/208 规则生成双模型训练数据`

### 方式二：命令行运行脚本

旧规则：

```powershell
python tools/prepare_dataset.py
```

新规则：

```powershell
python tools/prepare_custom_split.py
```

如果你想手动指定标准 YOLOv8 数据集目录：

```powershell
python tools/prepare_custom_split.py --dataset-dir D:\workspace\sheep-federated-trainer\datasets\sheep_raw\aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8
```

## 可视化训练怎么运行

```powershell
streamlit run tools/yolo_trainer_app.py
```

页面会提供：

- 运行环境状态卡片
- 目录说明
- 基础模型选择
- 旧规则与新规则两套数据准备入口
- 训练配置区
- 联邦训练辅助
- 训练结果查看区

如果你先执行了新规则切分，训练配置区会优先把默认 `data.yaml` 指到：

- `custom_split\client_a\data.yaml`
- `custom_split\client_b\data.yaml`

## 命令行训练怎么运行

训练客户端 A：

```powershell
python tools/run_train.py --client a --device 0
```

训练客户端 B：

```powershell
python tools/run_train.py --client b --device 0
```

如果当前没有可用 GPU，可以手动改成：

```powershell
python tools/run_train.py --client a --device cpu
```

## 如何确认当前正在使用 GPU

### 页面顶部状态卡片

页面顶部会显示：

- Python 版本
- torch 版本
- CUDA 是否可用
- GPU 名称
- 推荐 device 值
- 是否建议使用 `device=0`

### 训练配置区

如果你选择：

`device=0`

并且页面顶部显示 CUDA 可用，那么训练会真正把 `device=0` 传给 Ultralytics。

### 日志区

训练开始时，日志会明确打印：

- 当前使用设备
- 当前 batch
- 当前 workers
- 当前模型路径
- 当前 data.yaml 路径

## 推荐训练参数

如果 GPU 可用，可以先用：

- `device=0`
- `epochs=30`
- `batch=16`
- `workers=2` 或 `4`

如果显存不足，把 `batch` 降到 `8`。

如果当前只想先跑通流程，也可以用：

- `device=cpu`
- `epochs=30`
- `batch=8`
- `workers=2`

## 训练后模型输出在哪里

训练完成后，工具会自动把 `best.pt` 复制到：

- `D:\workspace\sheep-federated-trainer\models\trained\clientA_yolov8n.pt`
- `D:\workspace\sheep-federated-trainer\models\trained\clientB_yolov8n.pt`

如果你在页面里改了导出模型名，就会按你填写的新名字保存。

## 日志和报告文件

旧规则切分日志：

`D:\workspace\sheep-federated-trainer\logs\dataset_split_log.txt`

新规则切分日志：

`D:\workspace\sheep-federated-trainer\logs\custom_split_log.txt`

新规则切分报告：

`D:\workspace\sheep-federated-trainer\datasets\custom_split\split_report.json`

## 常见错误排查

### 1. 模型文件不存在

请确认：

- `models\base\yolov8n.pt` 已存在
- 或者你手动填写的模型路径是正确的

### 2. 标准 YOLOv8 数据集目录不存在

请确认目录存在：

`D:\workspace\sheep-federated-trainer\datasets\sheep_raw\aerial-sheep-y13yz-hs4wl-wzyo.v1i.yolov8`

### 3. train/images 或 train/labels 不存在

请确认标准数据集已经完整解压，并且目录中包含：

- `train\images`
- `train\labels`

### 4. 配对样本不足

新规则要求至少能成功配对 `1208` 对训练样本。

如果页面提示配对不足，请检查：

- 图片是否缺标签
- 标签是否缺图片
- 标签内容是否符合 YOLO txt 格式

### 5. data.yaml 读取失败

如果原始 `data.yaml` 无法读取，工具会自动回退为单类别 `sheep`，不会因此直接中断切分。

### 6. GPU 不可用

如果页面顶部显示：

- `CUDA 是否可用：否`

那么请先检查 PyTorch CUDA 环境，或者把训练配置改成：

`device=cpu`

### 7. GPU 训练时报 CUDA 错误

工具不会偷偷切到 CPU。

它会：

- 页面提示中文报错
- 在 `logs` 目录中写详细错误日志
- 提示你手动把 `device` 改为 `cpu`

### 8. 训练失败

请按下面顺序排查：

1. 当前 Conda 环境是否已激活
2. 是否已执行 `pip install -r requirements.txt`
3. 基础模型路径是否存在
4. `data.yaml` 是否存在
5. `device` 是否选对
6. 如果是 GPU，CUDA 环境是否可用

## 总结

当前项目保留三个主要入口：

1. 数据切分
   `python tools/prepare_dataset.py`
   `python tools/prepare_custom_split.py`
2. 可视化训练
   `streamlit run tools/yolo_trainer_app.py`
3. 命令行训练
   `python tools/run_train.py --client a --device 0`
   `python tools/run_train.py --client b --device 0`
