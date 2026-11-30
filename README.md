# DenoiseLab

**可复刻的 PyTorch / Jittor 双框架图像去噪项目。** 从官方数据下载、独立训练、传统基线、统一评价，到本地 Demo 和报告生成，提供完整执行路径。

输入一张灰度含噪图，网络学习预测噪声，再从输入中减去预测残差。项目用于理解图像处理、残差学习与公平实验设计，不是完整 DnCNN 论文复现。

本公开版本只包含脱敏源码、配置和技术文档。没有个人姓名、学号、原始课程材料、训练数据、预训练权重或预生成实验报告。默认随机种子为 **1337**，所有指标应由你自己的运行产生；没有下载完权重即可使用的假设。

## 能做什么

| 部分 | 实现 |
|---|---|
| 网络 | 5层3×3卷积、24隐藏通道、ReLU、16,081参数；输出噪声残差 |
| 双框架 | PyTorch/Jittor独立网络与训练，共享NumPy初始化及样本协议 |
| 基线 | 3×3均值、3×3中值、非局部均值（NLM）、含噪输入 |
| 数据 | BSDS500官方200/100/200划分；灰度、最长边256 |
| 评价 | σ=15/25/50；PSNR、SSIM、预热后的端到端耗时 |
| 验证 | 前向、SGD/Adam单步一致性；数据/模型哈希；逐图CSV汇总检查 |
| Demo | Tkinter图片加载、模拟加噪、方法/设备切换、结果保存 |
| 文档 | 根据实测结果生成中文Markdown、PDF和可编辑PPTX |

## 1. 安装

推荐 **Python 3.10** 独立环境。原开发环境为Windows 11 / Python 3.8.6 / RTX4060；该环境已运行两套框架。公开代码使用新的通用随机种子，旧实验数值不作为本版本的承诺。Linux有CI单元测试及手动完整实验工作流；只有对应工作流成功后，才能视为该环境已验证。

```bash
git clone https://github.com/Husir-2006/DenoiseLab.git
cd DenoiseLab
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux：

```bash
source .venv/bin/activate
# 如系统没有Tkinter：sudo apt install python3-tk
```

选择一种PyTorch构建，**先执行其中一条**：

```bash
# NVIDIA GPU，驱动须支持对应CUDA构建
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
# 或CPU
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

然后安装其余直接依赖：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-jittor.txt
python -m pip install -r requirements-docs.txt
```

Windows安装Jittor后执行：

```bash
python scripts/localize_jittor_cache.py
```

该脚本只修改当前虚拟环境的缓存路径逻辑，处理受限用户目录和MSVC路径长度问题，不修改运算实现。Windows固定Jittor **1.3.8.5**；Linux固定 **1.3.11.0**。首次导入Jittor可能下载编译器、CUDA/MKL并编译算子，耗时与磁盘占用明显高于后续运行。项目缓存位于`.runtime/`。详细说明见[环境与排障](docs/INSTALLATION.md)。

## 2. 先验证，再完整运行

无需下载数据或训练即可运行基础测试：

```bash
python -m unittest discover -s tests -v
```

完整研究流水线（下载约70MB官方压缩包，训练两个网络并评价）：

```bash
python scripts/reproduce.py --device cuda --documents
# CPU替代：python scripts/reproduce.py --device cpu --documents
```

`--documents`需要中文字体。Windows默认使用宋体；其他系统先将`DENOISELAB_FONT`设置为支持中文的TrueType字体绝对路径。去掉`--documents`可先只生成模型与实验结果。

内置报告/PPT是**默认配置专用模板**，会校验全部默认参数。自定义配置仍可训练和评价，但生成文档前必须同步修改模板及`document_protocol.py`校验，避免出现实验参数与文字描述不一致。不要直接删除校验来生成误标的报告。

流水线会失败即停止，不会用一种框架替代另一种框架。已有下载会复用；再次训练会覆盖本地对应权重和日志，请先备份你想保留的实验目录。不要同时运行多个计时基准。

### 分步命令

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

CPU环境将上面的`--device cuda`统一改成`--device cpu`。所有路径相对项目根目录；建议始终在项目根目录执行。

## 3. 打开Demo

至少先训练一种框架，或选择无需训练的传统滤波方法：

```bash
python -m denoiselab.demo
```

Windows也可双击`run_demo.bat`。加载图片后选择方法、设备、σ，点击“开始去噪”。若输入已经含噪，取消“原图模拟加噪”；没有干净参考图时不会显示PSNR/SSIM。全部输入转灰度并缩放到最长边256，输出不是原尺寸彩色修复。

## 4. 结果在哪里

| 路径 | 内容 |
|---|---|
| `data/` | 官方压缩包和按划分提取的图片 |
| `checkpoints/{pytorch,jittor}.npz` | 验证集选择的权重，无pickle加载 |
| `results/data_manifest.json` | 来源、图片列表、文件与像素哈希 |
| `results/environment.json` | 不含主机名、用户名的运行环境记录 |
| `results/parity*.json` | 前向与单步更新误差 |
| `results/<framework>/training.json` | 全部轮次、损失、验证得分、计时 |
| `results/<method>/per_image.csv` | 每种方法600条记录 |
| `results/figures/` | 指标、训练和固定示例对比图 |
| `docs/研究报告.*` | 由实测结果生成的Markdown/PDF |
| `docs/期末汇报.pptx` | 可编辑11页汇报 |

默认完整运行应产生 **6种方法×3档噪声×200张图片=3600条逐图记录**。`verify_delivery.py`核对记录数、集合、配置、权重哈希和聚合指标。报告生成器拒绝读取过期配置或已经更换权重的评价结果。

## 5. 文档与实验边界

- [复现实验协议](docs/REPRODUCIBILITY.md)：数据隔离、训练预算、随机数、验证与测试、计时口径。
- [已验证范围](docs/VALIDATION.md)：公开版完整复跑、单元测试、Demo 检查，以及尚未验证的环境边界。
- [结构与接口](docs/ARCHITECTURE.md)：模块职责、数据流、权重格式、如何扩展。
- [数据来源与使用](docs/DATA.md)：官方来源、引用、版权边界。
- [指标解释](docs/METRICS.md)：PSNR/SSIM与时间的含义和限制。
- [环境与排障](docs/INSTALLATION.md)：首次编译、Windows版本、字体、网络和设备问题。
- [贡献指南](CONTRIBUTING.md)、[安全与隐私](SECURITY.md)、[更新记录](CHANGELOG.md)。

这是单随机种子、20张固定验证图、灰度缩放与合成裁剪高斯噪声下的课程规模实验。不同设备/后端库会产生浮点差异，不保证跨机器逐位一致。没有证据时不要宣称对真实相机噪声有效、达到原论文结果，或某框架在所有硬件上更快。

## 参考与许可

残差学习思想参考：[Zhang et al., DnCNN, IEEE TIP 2017](https://arxiv.org/abs/1608.03981)。数据参考：[Arbelaez et al., BSDS500, IEEE TPAMI 2011](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)。框架：[PyTorch](https://pytorch.org/)、[Jittor](https://github.com/Jittor/jittor)。

本仓库自有代码采用[MIT许可](LICENSE)。依赖库、BSDS500图片及第三方资料保留各自许可和权利；MIT许可不覆盖它们。初始工程与文档由AI辅助编写，使用者应运行测试并核对实验结论。
