# 数据来源与使用

采用[UC Berkeley官方BSDS500页面](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)提供的自然图片。下载地址在`denoiselab/data.py`固定为官方BSR压缩包。约70MB压缩包包含图片与标注，本项目只提取train/val/test目录的常规JPEG文件；不使用分割标注。

执行`python -m denoiselab.data`将生成`data/`和`results/data_manifest.json`。提取时用文件名写入目标划分目录，不执行压缩包内容，不直接解压任意路径或符号链接。

训练200张、验证100张、测试200张；默认验证仅用前20张。原始文件和处理后像素哈希帮助检查完全重复和后续变更。这里将BSDS500用于合成噪声去噪，不声称在执行其分割任务的官方基准。

引用：P. Arbelaez, M. Maire, C. Fowlkes, J. Malik. *Contour Detection and Hierarchical Image Segmentation*. IEEE TPAMI, 33(5):898–916, 2011。

原始图片的权利属于各自权利人，仓库不分发完整数据集；代码的MIT许可不覆盖数据。重新发布图片、生成的对比图或衍生数据前，请查看官方说明和适用使用条件。不要将个人照片、文件路径或敏感元数据作为公开issue附件。
