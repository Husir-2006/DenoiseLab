# 结构与接口

```mermaid
flowchart LR
  A[官方BSDS500] --> B[灰度化 / 原始划分 / 哈希清单]
  B --> C[NumPy裁块与加噪]
  C --> D[PyTorch独立训练]
  C --> E[Jittor独立训练]
  D --> F[验证集选优 NPZ]
  E --> F
  F --> G[统一测试 CSV / JSON]
  G --> H[图表 / PDF / PPTX]
  F --> I[Tkinter Demo]
```

| 模块 | 职责 |
|---|---|
| `data.py` | 官方图片下载、受控提取、划分/哈希、灰度处理、训练样本与传统基线 |
| `models.py` | 两套网络定义、NumPy权重映射、独立优化器、推理和设备同步 |
| `train.py` | 训练轮次、验证选优、权重和日志 |
| `evaluate.py` | 固定测试噪声、指标、计时、示例、数据与权重指纹 |
| `parity.py` | 跨框架前向/反向/优化更新数值检查 |
| `environment.py` | 不包含用户名/主机名的依赖及硬件记录 |
| `demo.py` | 本地图形界面与可测试的`process`函数 |
| `report.py / slides.py` | 从已验证结果自动生成报告与演示稿 |
| `scripts/reproduce.py` | 失败即停止的完整执行链 |

## 数组与权重约定

- 单图：`float32[H,W]`，范围[0,1]。
- 网络输入：`float32[N,1,H,W]`；网络输出为同形状残差。
- 权重：NPZ内`w0/b0`到`w4/b4`；卷积权重顺序为`[out,in,3,3]`。
- 权重读取使用`allow_pickle=False`。模型配置保存在训练日志中，评价记录checkpoint哈希。
- `predict(model,image)`输出裁剪后的恢复图。
- `process(image,method,sigma,simulated,device,models)`返回实际输入、结果、可选全参考指标及耗时。真实含噪模式的指标为`None`。

Jittor设备标志是进程全局，因此每次训练或推理前恢复该模型的目标设备。Demo缓存按(method,device)分组；采用后台线程处理，避免阻塞界面。

## 扩展建议

新增基线先放入`baseline`并添加边界测试，再扩展评价命令和报告名称。改变网络结构需同时更新两后端和权重映射，先过parity再做训练。任何测试集结果变化必须对应新的实验配置与权重，不能只改图表数值。
