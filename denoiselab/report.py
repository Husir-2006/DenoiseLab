"""Generate figures and a source-grounded Chinese report from measured JSON."""
import json
import hashlib
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from .data import ROOT,config

NAMES={'noisy':'Noisy','mean':'Mean 3x3','median':'Median 3x3','nlm':'NLM','pytorch':'CNN / PyTorch','jittor':'CNN / Jittor'}

def run():
    from .document_protocol import validate_document_protocol
    validate_document_protocol(config())
    docs=ROOT/'docs';docs.mkdir(exist_ok=True)
    figures=ROOT/'results'/'figures';figures.mkdir(exist_ok=True)
    results={}
    for name in NAMES:
        p=ROOT/'results'/name/'evaluation.json'
        if p.exists():
            evidence=json.loads(p.read_text(encoding='utf-8'))
            if evidence['config']!=config():raise ValueError('Stale evaluation config: '+name)
            manifest_hash=hashlib.sha256((ROOT/'results/data_manifest.json').read_bytes()).hexdigest()
            if evidence.get('data_manifest_sha256')!=manifest_hash:raise ValueError('Dataset manifest changed: '+name)
            if name in ('pytorch','jittor'):
                weight_hash=hashlib.sha256((ROOT/'checkpoints'/(name+'.npz')).read_bytes()).hexdigest()
                if evidence.get('checkpoint_sha256')!=weight_hash:raise ValueError('Checkpoint changed: '+name)
            results[name]=evidence['summary']
    if len(results)!=6:raise RuntimeError('Need all 6 measured evaluation files before final report generation')
    training={k:json.loads((ROOT/'results'/k/'training.json').read_text(encoding='utf-8')) for k in ['pytorch','jittor']}
    parity=json.loads((ROOT/'results/parity.json').read_text(encoding='utf-8'))
    if not (ROOT/'results/environment.json').exists():
        from .environment import capture
        capture()
    environment=json.loads((ROOT/'results/environment.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name,rows in results.items():
        for ax,metric in zip(axes,['psnr','ssim']):
            ax.plot([r['sigma'] for r in rows],[r[metric] for r in rows],marker='o',label=NAMES[name])
            ax.set_xlabel('Noise sigma (0-255)');ax.set_ylabel('PSNR (dB)' if metric=='psnr' else 'SSIM');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.savefig(figures/'metrics.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name,r in training.items():
        for ax,key in zip(axes,['loss','val_psnr']):
            ax.plot([h['epoch'] for h in r['history']],[h[key] for h in r['history']],label=name)
            ax.set_xlabel('Epoch');ax.set_ylabel('Training MSE' if key=='loss' else 'Validation PSNR (dB)');ax.grid(alpha=.2);ax.legend()
    fig.savefig(figures/'training.png',dpi=180);plt.close(fig)
    name=sorted((ROOT/'results/inputs').glob('*_clean.png'))[0].name.replace('_clean.png','')
    files=[ROOT/'results/inputs'/(name+'_clean.png'),ROOT/'results/inputs'/(name+'_25.png')]+[
        ROOT/'results'/m/'examples'/(name+'_25.png') for m in ['mean','nlm','pytorch','jittor']]
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout='constrained')
    for ax,p,title in zip(axes.ravel(),files,['Clean','Noisy / sigma 25','Mean','NLM','PyTorch','Jittor']):
        ax.imshow(Image.open(p),cmap='gray',vmin=0,vmax=255);ax.set_title(title);ax.axis('off')
    fig.savefig(figures/'comparison.png',dpi=180);plt.close(fig)
    lines=['# 基于残差卷积神经网络的图像去噪系统',
    '## 传统滤波对比与 PyTorch/Jittor 双框架实现',
    '成员A  ｜ 成员B  ｜ 成员C ｜ 成员D ',
    '数字图像处理课程大作业 · 2026年11月30日',
    '## 1. 研究问题',
    '研究传统滤波与小型残差卷积网络在灰度高斯去噪上的效果差异，并检验相同网络在PyTorch与Jittor中的实现一致性。问题聚焦噪声抑制、结构保留和端到端推理耗时。',
    '## 2. 方法',
    '网络由5层3×3卷积构成，隐藏通道24，前4层使用ReLU，无BatchNorm，零填充保持尺寸。网络预测噪声残差，以含噪图减去预测残差并裁剪至[0,1]得到输出。训练损失为预测残差与实际噪声残差的均方误差。此为参考DnCNN残差思想的小型独立实现，不是原论文网络复现。',
    '传统基线包含3×3均值、3×3中值和OpenCV非局部均值。NLM参数h=0.8σ、模板7、搜索窗口21，处理前转uint8；此量化属于该基线处理链。基线参数事先固定，未用测试集搜索。',
    '## 3. 数据与实验协议',
    '实测环境：'+environment['platform']+'；Python '+environment['python']+'；GPU '+environment['gpu']+'。运行库记录：'+environment.get('jittor_windows_runtime',environment.get('runtime_note','见results/environment.json'))+'。两者库版本和编译目标可能不同，耗时反映记录的部署环境，不能单独归因于框架设计。',
    'BSDS500官方训练/验证/测试划分为200/100/200张。训练仅使用train，验证固定使用按文件名排序前20张val，测试使用全部200张test。保留了完整文件及处理后像素哈希，未发现跨划分完全重复。先划分再裁块。',
    '图像转灰度，保持比例将最长边限制为256。噪声σ为15、25、50（0–255尺度），添加后裁剪到[0,1]。训练混合三档噪声，40轮，每轮4096个40×40图块，batch32，Adam学习率0.001，seed=1337。验证固定σ=25，选取验证PSNR最高的模型。',
    '两框架共享NumPy初始化、训练样本顺序及噪声，分别独立反向传播和优化。Jittor原生Adam的epsilon位置不同，因此采用AdamW且weight_decay=0，与PyTorch Adam公式对齐。单种子课程实验不声称统计显著性。不同后端库的运算顺序仍可能使优化轨迹发生差异。',
    '## 4. 实测结果',
    '| 方法 | σ | PSNR/dB | SSIM | 推理/ms | 设备 |', '|---|---:|---:|---:|---:|---|']
    for method,rows in results.items():
        for r in rows:lines.append('| %s | %d | %.3f | %.4f | %.3f | %s |'%(NAMES[method],r['sigma'],r['psnr'],r['ssim'],r['milliseconds'],r['device']))
    lines += ['每个单元格对应200张测试图片的逐图平均。每图预热后重复3次，取端到端推理耗时中位数再平均；包含转换、传输和输出裁剪，不包含文件读取。传统方法运行于CPU，网络设备见表，不能直接推断纯算法速度优劣。',
    '![指标对比](../results/figures/metrics.png)',
    '## 5. 结果分析']
    for i,sigma in enumerate(config()['sigmas']):
        best=max(results,key=lambda k:results[k][i]['psnr'])
        gain=results['pytorch'][i]['psnr']-results['noisy'][i]['psnr']
        difference=results['jittor'][i]['psnr']-results['pytorch'][i]['psnr']
        lines.append('σ=%d时，PSNR最高的方法为%s（%.3f dB）；PyTorch网络相对含噪输入提升%.3f dB，Jittor与PyTorch相差%+.3f dB。以上结论仅限本次协议。'%(sigma,NAMES[best],results[best][i]['psnr'],gain,difference))
    lines += ['![输入输出对比](../results/figures/comparison.png)',
    '图像示例固定选择测试集中按文件名排序第一张，未按去噪效果挑选。更多前3张示例位于results目录。',
    '## 6. 双框架验证与训练',
    '相同初始化和输入的最大前向绝对误差为%.3g；一次SGD更新后的最大权重绝对误差为%.3g；网络参数量%d。该检查验证模型和反向传播的一致性，不等价于长期Adam训练结果必然一致。'%(parity['max_forward_abs_error'],parity['max_sgd_weight_abs_error'],parity['parameters'])]
    for k,v in training.items():
        lines.append('%s %s，训练设备%s：最佳轮次%d，验证PSNR %.3f dB，训练循环累计%.2f秒，训练与验证总计%.2f秒。首轮可能含编译与预热，不能将此总时间视为框架纯计算性能。'%(k,v['version'],v['device'],v['best_epoch'],v['best_val_psnr'],sum(r['train_seconds'] for r in v['history']),v['total_elapsed_seconds']))
    lines += ['![训练曲线](../results/figures/training.png)',
    '## 7. 系统演示',
    'Tkinter界面支持加载图片、选择框架或基线、选择噪声强度、展示输入输出、计算指标并保存PNG。模拟加噪时原图作为参考；真实含噪输入没有干净参考图，界面不计算PSNR/SSIM。Jittor缺失或权重不存在时显示错误，不替换成另一框架。',
    '## 8. 局限与后续工作',
    '仅单随机种子；验证只用20张；仅灰度缩放图；裁剪高斯噪声与真实相机噪声不同。小网络感受野有限，可能抹去纹理，不能保证对每张图都胜过传统方法。图像层面的平均值也不能代替局部结构观察。',
    '后续可用3个以上种子、完整验证集、原分辨率和真实噪声数据进行扩展，并增加参数消融。任何新增模型配置都应在验证集完成选择，再使用新的明确评估协议，避免反复查看测试结果调参。',
    '## 9. 成员与建议分工',
    '成员A：数据和基线；成员B：PyTorch与训练分析；成员C：Jittor、一致性检查和集成；成员D：Demo、图表与汇报。此为建议分工，需组员确认实际贡献；初始实现与实验由AI协助完成，答辩前应逐项运行、理解和复核。',
    '## 10. 参考资料',
    '[1] Zhang et al. Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising. IEEE TIP, 2017. https://arxiv.org/abs/1608.03981',
    '[2] Arbelaez et al. Contour Detection and Hierarchical Image Segmentation. IEEE TPAMI, 2011. https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html',
    '[3] Jittor 官方项目与安装说明：https://github.com/Jittor/jittor',
    '[4] PyTorch 官方文档：https://pytorch.org/docs/stable/']
    markdown=''
    for i,line in enumerate(lines):
        markdown += line + ('\n' if line.startswith('|') and i+1<len(lines) and lines[i+1].startswith('|') else '\n\n')
    (docs/'研究报告.md').write_text(markdown.rstrip()+'\n',encoding='utf-8')
    pdf(lines,docs/'研究报告.pdf')
    outline=['# 汇报提纲（建议8–10分钟）','1. 题目与四位成员：问题是什么，为什么选去噪。','2. 任务定义：干净图、含噪图、恢复图；解释sigma。','3. 传统方法：均值、中值、NLM与细节损失。','4. 残差CNN：预测噪声、从输入减去；展示5层结构。','5. 公平实验：官方划分、共享初始化、固定噪声、验证选优。','6. 定量结果：展示三档噪声PSNR/SSIM图，按真实结果解释。','7. 双框架：前向/SGD一致性、训练曲线、耗时口径。','8. 视觉结果：固定示例与局部细节，不只展示最好案例。','9. 现场Demo：加载图片→加噪→选框架→保存结果。','10. 局限与分工：真实噪声泛化、多随机种子、成员实际贡献。','答辩准备：为什么预测残差？为何训练目标是裁剪后的实际残差？如何避免裁块泄漏？为何不能直接比较CPU和GPU速度？为什么NLM可能更好？']
    (docs/'汇报提纲.md').write_text('\n\n'.join(outline),encoding='utf-8')
    print('Report and figures generated:',docs)

def pdf(lines,path):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib import colors
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image as RLImage,Table,TableStyle
    from xml.sax.saxutils import escape
    font=os.environ.get('DENOISELAB_FONT',r'C:\Windows\Fonts\simsun.ttc')
    if not Path(font).exists():raise RuntimeError('Set DENOISELAB_FONT to a Chinese TrueType font for PDF generation')
    pdfmetrics.registerFont(TTFont('CJK',font))
    styles={name:ParagraphStyle(name,fontName='CJK',fontSize=size,leading=leading,spaceAfter=10,wordWrap='CJK',allowWidows=0,allowOrphans=0,keepWithNext=name!='body',textColor=colors.HexColor('#223144')) for name,size,leading in [('body',10,16),('title',21,29),('heading',14,21)]}
    story=[];table=[]
    def flush():
        if not table:return
        t=Table(table,colWidths=[135,35,65,65,65,65],repeatRows=1)
        t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'CJK'),('FONTSIZE',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),6),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eef4')),('LINEBELOW',(0,0),(-1,0),.5,colors.gray),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7fa')])]))
        story.extend([t,Spacer(1,12)]);table.clear()
    for line in lines:
        if line.startswith('|'):
            if not line.startswith('|---'):table.append([s.strip() for s in line.strip('|').split('|')])
            continue
        flush()
        if line.startswith('!['):
            file=(path.parent/line.split('](')[1][:-1]).resolve()
            with Image.open(file) as im:w,h=im.size
            story.extend([RLImage(str(file),width=490,height=490*h/w),Spacer(1,12)])
        else:
            key='title' if line.startswith('# ') else ('heading' if line.startswith('## ') else 'body')
            story.append(Paragraph(escape(line.lstrip('# ')),styles[key]))
    flush()
    def footer(canvas,doc):
        canvas.setFont('CJK',8);canvas.drawString(40,24,'DenoiseLab | 数字图像处理课程大作业');canvas.drawRightString(555,24,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(595,842),rightMargin=40,leftMargin=40,topMargin=40,bottomMargin=42,title='DenoiseLab 双框架图像去噪研究报告').build(story,onFirstPage=footer,onLaterPages=footer)

if __name__=='__main__':run()
