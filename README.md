<p align="center"><img src="docs/assets/banner.svg" alt="DenoiseLab" width="100%"></p>

<p align="center">
  <a href="https://github.com/Husir-2006/DenoiseLab/actions/workflows/tests.yml"><img src="https://github.com/Husir-2006/DenoiseLab/actions/workflows/tests.yml/badge.svg" alt="Core tests"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.4.1">
  <img src="https://img.shields.io/badge/Jittor-dual_framework-16866A" alt="Jittor">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
</p>

<p align="center"><strong>双框架图像去噪实验平台</strong><br>从数据准备、残差网络训练到效果对比、交互演示和报告生成。</p>
<p align="center"><a href="#去噪效果">效果预览</a> · <a href="#快速开始">快速开始</a> · <a href="#一键复刻">一键复刻</a> · <a href="docs/REPRODUCIBILITY.md">实验协议</a> · <a href="docs/INSTALLATION.md">安装指南</a></p>

## 项目亮点

- **双框架独立实现** — PyTorch 与 Jittor 分别完成前向、反向传播与优化，共享初始化和训练样本。
- **六种方法统一对比** — 含噪输入、均值、中值、NLM，以及两套残差 CNN，覆盖三档噪声强度。
- **轻量残差网络** — 5 层卷积、24 隐藏通道、16,081 个参数，学习噪声残差并恢复图像。
- **完整实验流水线** — 自动下载 BSDS500、训练、评价、核验并生成图表、PDF 和可编辑 PPT。
- **桌面交互 Demo** — 加载图片、模拟加噪、切换方法与设备、查看指标、保存结果。
- **可追溯的实验记录** — 逐图 CSV、训练曲线、环境记录、数据与模型哈希，以及跨框架数值检查。

## 去噪效果

<p align="center"><img src="docs/assets/comparison.png" alt="BSDS500 fixed test image: clean, noisy, mean, NLM, PyTorch and Jittor outputs" width="100%"></p>

固定测试样例，σ=25。残差 CNN 在抑制噪声的同时保留主体边缘；图中展示同一含噪输入经过不同方法处理的结果。

### BSDS500 测试结果

200 张测试图，灰度图像最长边 256，seed=1337；每项为逐图指标的平均值。

| 方法 | PSNR σ15 | SSIM σ15 | PSNR σ25 | SSIM σ25 | PSNR σ50 | SSIM σ50 |
|---|---:|---:|---:|---:|---:|---:|
| Noisy input | 24.747 | 0.6311 | 20.432 | 0.4571 | 14.881 | 0.2466 |
| Mean 3×3 | 26.015 | 0.7520 | 24.844 | 0.6622 | 21.872 | 0.4788 |
| Median 3×3 | 26.118 | 0.7271 | 24.352 | 0.6121 | 20.631 | 0.4106 |
| NLM | 28.195 | 0.8381 | 25.913 | 0.7440 | 23.049 | 0.5686 |
| **CNN · PyTorch** | 29.490 | 0.8519 | 27.191 | 0.7716 | 23.938 | 0.6115 |
| **CNN · Jittor** | 29.462 | 0.8501 | 27.168 | 0.7697 | 23.871 | 0.6079 |

PSNR 单位为 dB；PSNR、SSIM 越高越好。两套 CNN 各训练 40 轮，按验证集 PSNR 选择模型。完整流程生成 **3,600 条逐图评估记录**。

<details>
<summary><strong>展开指标与训练曲线</strong></summary>

![三档噪声下的指标对比](docs/assets/metrics.png)

![训练损失与验证 PSNR](docs/assets/training.png)

实测环境：Windows 11 · RTX 4060 Laptop GPU · PyTorch 2.4.1+cu121 · Jittor 1.3.8.5。实验设置见[复现实验协议](docs/REPRODUCIBILITY.md)，检查记录见[验证记录](docs/VALIDATION.md)。

</details>

## 快速开始

### 1. 创建环境

推荐 Python 3.10，在项目根目录执行：

```bash
git clone https://github.com/Husir-2006/DenoiseLab.git
cd DenoiseLab
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux
source .venv/bin/activate
```

### 2. 安装依赖

选择对应设备的 PyTorch 构建，执行其中一条：

```bash
# NVIDIA GPU
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# CPU
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-jittor.txt
python -m pip install -r requirements-docs.txt
```

Windows 安装 Jittor 后执行缓存配置：

```bash
python scripts/localize_jittor_cache.py
```

Windows 使用 Jittor 1.3.8.5，Linux 使用 1.3.11.0，依赖文件自动选择版本。首次启动 Jittor 会准备编译工具和算子缓存，请预留网络与数 GB 磁盘空间。Linux 桌面 Demo 需要 `python3-tk`。详细环境配置见[安装指南](docs/INSTALLATION.md)。

## 一键复刻

```bash
# GPU：数据准备 → 双框架训练 → 六方法评价 → 核验
python scripts/reproduce.py --device cuda

# 同时生成中文 PDF 与 PPT
python scripts/reproduce.py --device cuda --documents

# CPU 运行
python scripts/reproduce.py --device cpu --documents
```

默认配置已提供在 `config.json`：40 轮、每轮 4096 个 40×40 图块、batch32、学习率 0.001、σ=15/25/50。模型由本地训练生成；再次运行会更新对应模型与结果。

文档生成使用默认实验配置。Windows 默认宋体；Linux 设置 `DENOISELAB_FONT` 为中文 TrueType 字体路径。自定义实验与报告模板的配置方式见[实验协议](docs/REPRODUCIBILITY.md)。

<details>
<summary><strong>分步运行命令</strong></summary>

```bash
python -m denoiselab.environment
python -m denoiselab.data
python -m denoiselab.parity
python -m denoiselab.train --framework pytorch --device cuda
python -m denoiselab.train --framework jittor --device cuda
python -m denoiselab.evaluate --method noisy
python -m denoiselab.evaluate --method mean
python -m denoiselab.evaluate --method median
python -m denoiselab.evaluate --method nlm
python -m denoiselab.evaluate --method pytorch --device cuda
python -m denoiselab.evaluate --method jittor --device cuda
python scripts/verify_delivery.py
python -m denoiselab.report
python -m denoiselab.slides
```

CPU 环境将网络命令中的 `--device cuda` 改为 `--device cpu`。

</details>

## 交互式 Demo

```bash
python -m denoiselab.demo
```

Windows 也可双击 `run_demo.bat`。

1. 打开图片，选择去噪方法、设备和噪声强度。
2. 点击「开始去噪」，并排查看原图、实际输入和去噪结果。
3. 查看 PSNR / SSIM，点击「保存结果」导出 PNG。

模拟加噪模式使用原图计算指标；处理已有噪声的图片时，取消「原图模拟加噪」。输入统一转为灰度并缩放到最长边 256。均值、中值和 NLM 可直接使用，CNN 方法先完成对应框架训练。

## 系统架构

```mermaid
flowchart LR
    A[BSDS500] --> B[灰度预处理与固定划分]
    B --> C[共享初始化与样本协议]
    C --> D[PyTorch 独立训练]
    C --> E[Jittor 独立训练]
    B --> F[Mean / Median / NLM]
    D --> G[统一评价与逐图记录]
    E --> G
    F --> G
    G --> H[图表与 PDF / PPT]
    D --> I[交互式 Demo]
    E --> I
    F --> I
```

| 目录 | 内容 |
|---|---|
| `denoiselab/` | 数据、模型、训练、评价、Demo 与报告生成 |
| `scripts/` | 一键复刻、Windows 缓存配置、结果核验 |
| `tests/` | 采样、模型、指标与文档配置测试 |
| `docs/` | 安装、实验协议、架构、数据与指标文档 |
| `.github/workflows/` | 自动单元测试、手动完整 CPU 实验 |

### 运行产物

| 路径 | 内容 |
|---|---|
| `checkpoints/` | 验证集选择的 PyTorch / Jittor NPZ 权重 |
| `results/<framework>/training.json` | 每轮损失、验证指标、最佳轮次与计时 |
| `results/<method>/per_image.csv` | 每种方法 600 条逐图评估记录 |
| `results/figures/` | 效果对比、指标图与训练曲线 |
| `results/environment.json` | 依赖版本与设备信息 |
| `results/data_manifest.json` | 数据划分与文件哈希 |
| `docs/研究报告.*` | 实验结果生成的 Markdown / PDF |
| `docs/期末汇报.pptx` | 可编辑的 11 页汇报 |

## 测试与开发

```bash
python -m unittest discover -s tests -v
python scripts/verify_delivery.py  # 完成全套实验后执行
```

GitHub Actions 在每次 push 和 pull request 自动执行单元测试；完整 CPU 实验可从 Actions 手动启动。开发接口与扩展方式见[架构文档](docs/ARCHITECTURE.md)和[贡献指南](CONTRIBUTING.md)。

## 文档导航

| 文档 | 内容 |
|---|---|
| [安装指南](docs/INSTALLATION.md) | 环境准备、Jittor 首次编译与常见问题 |
| [实验协议](docs/REPRODUCIBILITY.md) | 数据划分、随机数、优化器与模型选择 |
| [系统架构](docs/ARCHITECTURE.md) | 模块职责、接口与权重格式 |
| [数据说明](docs/DATA.md) | BSDS500 来源与处理流程 |
| [指标说明](docs/METRICS.md) | PSNR、SSIM 与端到端计时 |
| [验证记录](docs/VALIDATION.md) | 完整流水线与测试记录 |
| [更新日志](CHANGELOG.md) | 版本变化 |

## 致谢与许可

残差学习参考 [DnCNN · Zhang et al., 2017](https://arxiv.org/abs/1608.03981)，数据使用 [BSDS500 · UC Berkeley](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)。感谢 [PyTorch](https://pytorch.org/) 与 [Jittor](https://github.com/Jittor/jittor) 社区。

代码采用 [MIT License](LICENSE)。数据集与依赖遵循各自许可。
