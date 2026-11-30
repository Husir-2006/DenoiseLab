# 验证记录

## 完整流水线

默认配置seed=1337，执行`python scripts/reproduce.py --device cuda --documents`，15个步骤全部完成。

| 检查 | 结果 |
|---|---|
| BSDS500数据准备 | 官方200/100/200划分及文件清单生成 |
| 跨框架数值检查 | CPU前向、SGD、Adam单步检查通过 |
| PyTorch独立训练 | 40轮完成，验证集选择最佳模型 |
| Jittor独立训练 | 40轮完成，验证集选择最佳模型 |
| 全测试集评价 | 6方法×3噪声×200图片，共3600条记录 |
| 产物核验 | 配置、数据、模型哈希及聚合指标通过 |
| 文档生成 | 图表、中文Markdown/PDF、11页PPTX生成成功 |
| 单元测试 | 7项通过 |
| 桌面Demo | 三面板绑定、模型推理、真实含噪输入处理通过 |

运行环境：Windows 11、Python 3.8.6、RTX 4060 Laptop GPU，PyTorch 2.4.1+cu121、Jittor 1.3.8.5。复跑使用本地官方数据压缩包与编译缓存，两个网络从头训练。首页效果图与指标表来自此次实验。

## 持续集成

`Core tests`在每次push或pull request执行Ubuntu / Python 3.11 / PyTorch CPU单元测试。

完整CPU实验工作流位于`.github/workflows/research-cpu.yml`，可在GitHub Actions页面手动触发，完成后下载实验产物。

## 本地检查

```bash
python -m unittest discover -s tests -v
python scripts/verify_delivery.py
```

`results/environment.json`保存本次运行环境；`verify_delivery.py`核对数据、配置、模型和结果，确保实验产物彼此对应。
