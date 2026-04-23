# 慧眼轨交：基于YOLO-LLaVA 双模型协同的地铁场景智能监管系统

基于 **LLaVA（大语言视觉模型）** 与 **YOLOv11（目标检测）** 双模型协同的地铁不文明行为实时监测系统。

## 项目简介

本系统通过手机摄像头或网络摄像头采集地铁车厢内的实时画面，利用双 AI 模型联合分析，自动识别 **11 类不文明行为**：

> 乞讨、吃东西、斗殴、携带明火、躺卧、卖艺、携带宠物、骑行、推销、吸烟、乱扔垃圾

### 系统架构

| 模块 | 技术 | 功能 |
|------|------|------|
| Web 前端 | HTML + Bootstrap + JavaScript | 实时画面展示、违规记录列表、人工复核界面 |
| Web 后端 | Flask | 路由管理、会话管理、截图上传与分析调度 |
| 语义分析 | LLaVA-Interleave-Qwen-0.5B + LoRA 微调 | 理解图像语义，输出行为类别与分析报告 |
| 目标检测 | YOLOv11n 微调 | 快速定位不文明行为目标，输出检测框坐标 |
| 双模型决策 | 自定义逻辑 | 对比两个模型结果：一致则确认，不一致则提交人工复核 |

---

## 环境要求

### 硬件要求

- **NVIDIA GPU**（必须，推荐显存 ≥ 4GB）
- 系统内存 ≥ 8GB

### 软件要求

- **操作系统**：Windows 10/11 或 Ubuntu 20.04+
- **Python**：3.10 ~ 3.11（推荐 3.11）
- **CUDA**：12.1（与 PyTorch 版本对应）
- **NVIDIA 驱动**：≥ 530.xx（支持 CUDA 12.1）

### 检查 CUDA 环境

打开终端执行以下命令，确认 CUDA 已正确安装：

```bash
# 查看 NVIDIA 驱动及 CUDA 版本
nvidia-smi
```

输出中应包含类似 `CUDA Version: 12.1` 的信息。

---

## 安装与部署

### 第一步：克隆/下载项目

将项目文件夹下载到本地，确保目录结构如下：

```
项目/
├── app.py                  # Flask 主应用
├── llava_function.py       # LLaVA 推理模块
├── yolo_function.py        # YOLO 推理模块
├── llava_train.py          # LLaVA LoRA 训练脚本
├── yolo_train.py           # YOLO 训练脚本
├── dataset.py              # 数据集加载
├── utils.py                # LoRA 工具函数
├── requirements.txt        # Python 依赖清单
├── user_info.db            # 用户数据库（SQLite）
├── LoRA/                   # LoRA 模块实现
│   ├── lora_config.py      # LoRA 超参数配置
│   └── lora_layer.py       # LoRA 层实现
├── llava-interleave-qwen-0.5b-hf/  # LLaVA 基座模型文件
├── weight/                 # 模型权重
│   ├── LoRA.bin            # LLaVA LoRA 微调权重
│   └── yolo11n.pt          # YOLO 预训练权重
├── runs/detect/train/weights/
│   └── best.pt             # YOLO 微调后的最优权重
├── data/                   # 训练数据集
├── test_data/              # 测试图片
├── templates/              # HTML 页面模板
├── static/                 # 静态资源（CSS/JS/图片）
└── uml/                    # UML 设计文档
```

### 第二步：下载并安装 Python 3.11

本项目需要 **Python 3.11** 版本（3.10 也可）。

**下载地址：** https://www.python.org/downloads/release/python-3117/

页面底部选择对应系统的安装包：

| 操作系统 | 下载文件 |
|---------|---------|
| Windows 64位 | `Windows installer (64-bit)` |
| macOS | `macOS 64-bit universal2 installer` |
| Linux | 通常使用系统包管理器安装（见下方） |

**Windows 安装注意事项：**

1. 运行安装程序时，**务必勾选** `Add Python 3.11 to PATH`（底部复选框）
2. 点击 `Install Now` 完成安装
3. 安装完成后，打开终端验证：

```bash
python --version
# 应输出：Python 3.11.x
```

> 如果系统中已有其他 Python 版本，可使用 `py -3.11` 来指定 3.11 版本。

**Linux（Ubuntu）安装：**

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3.11-dev
```

### 第三步：创建 Python 虚拟环境

```bash
# 进入项目目录
cd 项目
```

**Windows：**
```cmd
py -3.11 -m venv venv
```

**Linux：**
```bash
python3.11 -m venv venv
```

### 第四步：激活虚拟环境

**Windows（PowerShell）：**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows（CMD）：**
```cmd
.\venv\Scripts\activate.bat
```

**Linux / macOS：**
```bash
source venv/bin/activate
```

激活后，终端提示符前会出现 `(venv)` 标识。

### 第五步：安装 Python 依赖

根据你的操作系统和硬件环境，选择对应的依赖文件：

| 环境 | 安装命令 |
|------|------|
| **Windows + GPU** | `pip install -r requirements.txt` |
| **Windows + CPU** | `pip install -r requirements_win_cpu.txt` |
| **Linux + GPU** | `pip install -r requirements_linux_gpu.txt` |
| **Linux + CPU** | `pip install -r requirements_linux.txt` |

例如在 Windows 有 GPU 的环境下：

```bash
pip install -r requirements.txt
```

> **说明：**
> - 安装过程较慢（PyTorch 约 2GB），请耐心等待
> - 如遇网络问题，可添加国内镜像源加速：
>   ```bash
>   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
>   ```

### 第六步：验证安装

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA可用:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无')"
```

正常输出示例（GPU 版本）：
```
PyTorch: 2.10.0
CUDA可用: True
GPU: NVIDIA GeForce RTX 3060
```

CPU 版本输出示例：
```
PyTorch: 2.10.0+cpu
CUDA可用: False
GPU: 无
```

> GPU 版本如果显示 `CUDA可用: False`，请检查 NVIDIA 驱动和 CUDA 版本是否正确。

---

## 启动应用

### 启动 Flask 服务

```bash
# 确保虚拟环境已激活
# Windows
.\venv\Scripts\python.exe app.py

# Linux
python app.py
```

启动成功后会看到：

```
🌟 Flask 应用已启动
🔗 访问地址: http://127.0.0.1:5000
==================================================
 * Serving Flask app 'app'
 * Running on http://127.0.0.1:5000
```

> ⚠️ **首次启动较慢**（约 30-60 秒），因为需要加载 LLaVA 和 YOLO 模型到 GPU 显存中。

### 访问系统

在浏览器中打开：**http://127.0.0.1:5000**

---

## 使用指南

### 1. 连接手机摄像头

本系统支持通过手机摄像头作为监控源，推荐使用 **IP 摄像头** 类 App（如 IP Webcam）：

1. 在手机上安装并打开 IP 摄像头 App
2. 手机和电脑连接**同一局域网（WiFi）**
3. App 会显示视频流地址，例如：`http://10.69.181.245:8080`

### 2. 开始实时监测

1. 进入 **实时监测** 页面（`/model_predict`）
2. 在 **视频流地址** 输入框中填入摄像头地址，例如：`http://10.69.181.245:8080/video`
3. 点击 **"应用"** 确认画面正常显示
4. 点击 **"开始识别"** 启动 AI 分析

### 3. 查看识别结果

- 系统自动抓取画面帧并送入双模型分析
- 检测到不文明行为后，右侧 **记录列表** 自动更新
- 点击 **"查看详情"** 可查看 LLaVA 分析报告和 YOLO 检测框
- 如果两个模型结果不一致，会标记为 **"人工复核"**，可手动填写复核意见

---

## 项目文件说明

| 文件 | 说明 |
|------|------|
| `app.py` | Flask 主应用，包含所有路由和分析调度逻辑 |
| `llava_function.py` | LLaVA 模型加载与推理，输出行为类别和分析报告 |
| `yolo_function.py` | YOLO 模型加载与推理，输出目标类别和检测框坐标 |
| `utils.py` | LoRA 层替换和权重加载工具函数 |
| `dataset.py` | 训练用数据集类（PyTorch Dataset） |
| `llava_train.py` | LLaVA LoRA 微调训练脚本 |
| `yolo_train.py` | YOLOv11 微调训练脚本（含 TensorBoard 日志） |
| `LoRA/lora_layer.py` | 手动实现的 LoRA 层（低秩适配） |
| `LoRA/lora_config.py` | LoRA 超参数：rank=32, alpha=8 |

---

## 常见问题

### Q: `bitsandbytes` 在 Windows 上安装失败？

`bitsandbytes` 官方对 Windows 支持有限，可尝试：

```bash
pip install bitsandbytes-windows
```

或使用 WSL2（Windows Subsystem for Linux）运行本项目。

### Q: 启动时报 `CUDA out of memory`？

LLaVA 模型使用 INT8 量化加载，显存占用约 1-2GB。如果显存不足：
- 关闭其他占用 GPU 的程序
- 确认没有其他 Python 进程占用显存：`nvidia-smi`

### Q: 视频流画面无法显示？

- 确认手机和电脑在**同一局域网**
- 确认摄像头 App 正在运行且未被防火墙拦截
- 在浏览器中直接访问视频流地址（如 `http://10.69.181.245:8080/video`）确认可以看到画面

### Q: 页面显示但无法抓帧分析？

- 视频流需要支持 MJPEG 格式
- 检查浏览器控制台（F12）是否有跨域（CORS）错误
- 部分摄像头 App 需要在设置中开启 MJPEG 输出

---

## 技术栈

| 类别 | 技术 |
|------|------|
| 后端框架 | Flask 3.x |
| 深度学习框架 | PyTorch 2.10.0（支持 GPU / CPU） |
| 视觉语言模型 | LLaVA-Interleave-Qwen-0.5B |
| 目标检测 | Ultralytics YOLOv11n |
| 参数高效微调 | 手动实现 LoRA（rank=32, alpha=8） |
| 模型量化 | BitsAndBytes INT8 量化 |
| 前端 UI | Bootstrap 5 + FontAwesome |
| 数据库 | SQLite（用户信息） |
