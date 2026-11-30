# 安装与排障

## 推荐路径

使用Python3.10虚拟环境；先按CPU/GPU需求安装PyTorch，再装基础依赖、对应平台Jittor和可选文档依赖。Windows执行`python scripts/localize_jittor_cache.py`。不要使用系统环境运行此兼容脚本，它会拒绝修改虚拟环境之外的包。

Windows默认Jittor1.3.8.5。本项目实际调试中，1.3.9.14和1.3.11.0的预打包`data.gz`在MSVC出现成员指针转换错误；关闭该数据包后又出现未解析符号。故未保留这种不完整的临时方案，采用可运行的较早版本。Linux依赖固定1.3.11.0。

Jittor依据[官方安装机制](https://cg.cs.tsinghua.edu.cn/jittor/download/)可能下载MSVC、CUDA/cuDNN、MKL等，Windows首次配置需要数GB可用空间和网络。CUDA11.2运行库在较新的GPU上可能使用向后兼容编译目标。现有PyTorch能够使用GPU，不代表Jittor已经完成自己的编译准备。

## 已处理的Windows问题

| 现象 | 处理 |
|---|---|
| 在用户`.cache`目录PermissionError | 兼容脚本让Jittor先遵守JITTOR_HOME |
| 算子生成文件提示Invalid argument/路径过长 | 兼容脚本启用短项目缓存`.runtime/build1385` |
| MSVC临时文件不可写 | 模型启动时将进程TEMP/TMP指向`.runtime/tmp` |
| 可选cuTT库耗时编译 | 默认`use_cutt=0`；该卷积网络不依赖cuTT |
| pip默认源下载慢 | 可使用可信镜像；例如清华PyPI镜像，不关闭TLS验证 |

兼容脚本只改缓存路径配置，不改网络算子或优化器。安装或升级Jittor后可能需重新执行；脚本找不到预期代码时会停止，避免盲目改包。

## 常见运行问题

- **找不到模型**：先训练对应框架；Demo也可先选择mean/median/nlm。
- **没有GPU**：统一使用`--device cpu`。不要静默把某一个框架换成CPU后宣称公平速度比较。
- **缺少tkinter**：Linux通常需要系统包`python3-tk`；远程无桌面机器使用训练/评价CLI。
- **中文PDF字体缺失**：设置`DENOISELAB_FONT`为支持中文的TrueType字体。Windows默认宋体；不自动下载或分发字体。
- **报告提示旧配置或权重不匹配**：重新生成与当前模型对应的评价结果；不要删除哈希检查来强行生成报告。
- **首次运行很慢**：Jittor在编译算子，查看终端输出。稳态计时会预热，首次成本不与后续耗时混淆。
- **Python版本过新导致安装失败**：回到推荐Python3.10。固定依赖不是对所有Python版本的兼容承诺。

运行`python -m denoiselab.environment`获取不含用户名/主机名的版本信息。提issue时附简化错误和此文件；不要粘贴包含私密目录、凭据或个人照片的整段日志。
