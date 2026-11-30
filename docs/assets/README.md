# 展示素材

- `banner.svg`：项目横幅，SVG矢量绘制。
- `comparison.png`：固定BSDS500测试图，σ=25，同一输入的处理效果。
- `metrics.png`：seed=1337，六方法在200张测试图上的平均PSNR与SSIM。
- `training.png`：两套框架各40轮的训练损失与验证PSNR。

三张PNG由默认协议实际运行后的`python -m denoiselab.report`生成，展示图保留在此目录；复刻运行的图表输出到`results/figures/`。BSDS500图片来源见[数据说明](../DATA.md)。
