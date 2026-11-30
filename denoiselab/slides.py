"""Create an editable 11-slide presentation from verified experiment artifacts."""
import json
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from .data import ROOT,config

def run():
    from .document_protocol import validate_document_protocol
    validate_document_protocol(config())
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    ink='183C35';green='167A62';muted='5B6B66';white='FFFFFF'
    def text(s,x,y,w,h,value,size=22,color=ink,bold=False):
        tf=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame
        tf.word_wrap=True;tf.margin_left=0;tf.margin_right=0
        for i,line in enumerate(value.split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Microsoft YaHei';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(12)
        return tf
    def slide(title,subtitle=''):
        s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=RGBColor.from_string(white)
        text(s,.65,.45,12,1,title,32,bold=True)
        if subtitle:text(s,.65,1.35,12,.6,subtitle,15,muted)
        text(s,.65,7.06,11,.25,'DenoiseLab  /  数字图像处理课程大作业',10,muted)
        text(s,12.1,7.06,.6,.25,str(len(prs.slides)),10,muted)
        return s
    def card(s,x,y,w,h,title,body):
        sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string('EFF5F2');sh.line.fill.background()
        text(s,x+.22,y+.2,w-.44,.6,title,23,green,True);text(s,x+.22,y+.95,w-.44,h-1.05,body,18)
    def pic(s,name,x,y,w):s.shapes.add_picture(str(ROOT/'results/figures'/name),Inches(x),Inches(y),width=Inches(w))
    data={m:json.loads((ROOT/'results'/m/'evaluation.json').read_text())['summary'] for m in ['noisy','mean','median','nlm','pytorch','jittor']}
    parity=json.loads((ROOT/'results/parity.json').read_text())
    s=slide('');s.background.fill.fore_color.rgb=RGBColor.from_string(ink)
    text(s,.8,.8,11,1,'DenoiseLab',45,white,True)
    text(s,.8,2.05,11,1.5,'基于残差卷积神经网络的\n图像去噪系统',34,white,True)
    text(s,.8,4,11,.7,'传统滤波对比与 PyTorch / Jittor 双框架实现',22,'A7D7C3')
    text(s,.8,5.35,11,1.2,'成员A     成员B \n成员C    成员D ',19,white)
    s=slide('研究问题：去掉噪声，能否留住细节？','输入是含噪灰度图，输出是恢复图像；采用可控的合成高斯噪声。')
    card(s,.7,2.1,3.8,3.5,'01 / 去噪效果','PSNR 衡量像素误差\nSSIM 衡量结构相似性\n观察边缘与纹理')
    card(s,4.75,2.1,3.8,3.5,'02 / 方法比较','均值、中值、NLM\n小型残差 CNN\n不预设网络一定最好')
    card(s,8.8,2.1,3.8,3.5,'03 / 双框架','相同模型和训练协议\n分别训练与测试\n分析数值和时间差异')
    s=slide('数据与划分：从原始图片开始隔离','BSDS500 官方划分；图片用于去噪研究，不使用分割标注。')
    for x,num,title,body in [(0.7,'200','训练图像','随机40×40裁块\n每轮4096块'),(4.75,'100','验证图像','固定前20张选模型\n不看测试集调参'),(8.8,'200','测试图像','完整200张统一测试\n每档噪声固定种子')]:
        card(s,x,2.15,3.8,3.6,title,body);text(s,x+.25,5.1,3.2,.8,num,35,green,True)
    text(s,.8,6.25,11.7,.55,'灰度化 · 最长边256 · σ=15 / 25 / 50 · 跨集合文件与像素哈希检查',17)
    s=slide('方法：预测噪声残差，再从输入中减去','独立实现的小型网络，参考 DnCNN 残差学习思想；不声称复现原论文模型。')
    for i,(title,body) in enumerate([('含噪输入','1 × H × W'),('卷积 + ReLU','4层 / 24通道'),('输出卷积','1通道噪声残差'),('输入 − 残差','裁剪至[0,1]')]):
        card(s,.7+i*3.15,2.35,2.95,2.65,title,body)
    text(s,.85,5.55,11.6,1,'5层3×3卷积，无BatchNorm；参数量 %s\n损失：预测残差与实际残差（含噪图 − 干净图）的均方误差'%format(parity['parameters'],','),21)
    s=slide('实验条件：两条实现，一套协议')
    card(s,.7,1.9,5.8,4.45,'共享条件','NumPy初始权重与随机样本\n40轮 / batch32 / 学习率0.001\n三档噪声混合训练\n验证PSNR选择最佳模型')
    card(s,6.75,1.9,5.8,4.45,'数值检查','前向最大误差 %.2g\nSGD单步权重误差 %.2g\nAdam公式对齐，单步检查\n计时预热并同步GPU'%(parity['max_forward_abs_error'],parity['max_sgd_weight_abs_error']))
    s=slide('定量结果：三档噪声，完整测试集','每个点均为200张图片的逐图平均；相同输入噪声用于所有方法。');pic(s,'metrics.png',.8,2,11.7)
    s=slide('中等噪声：从指标读出实际差异','σ=25；本页数值由实验JSON自动生成。')
    for i,m in enumerate(['noisy','nlm','pytorch','jittor']):
        r=data[m][1];card(s,.7+i*3.15,2.2,2.95,3.65,m,'PSNR\n%.2f dB\nSSIM %.4f'%(r['psnr'],r['ssim']))
    text(s,.8,6.2,11.5,.6,'传统方法为CPU，网络设备见报告；不把跨设备耗时差异解释为纯算法优势。',16)
    s=slide('视觉结果：固定示例，不挑最好图片','测试集按文件名排序第一张；更多示例见 results。');pic(s,'comparison.png',2.67,1.9,8.0)
    s=slide('训练曲线：验证选优，独立训练','训练首轮可能包含即时编译与预热；比较时间时应明确统计边界。');pic(s,'training.png',.8,2,11.7)
    s=slide('现场演示：从图片输入到恢复结果')
    for i,(title,body) in enumerate([('打开图片','JPG / PNG / BMP'),('模拟加噪','选择15 / 25 / 50'),('选择方法','两框架或传统滤波'),('结果展示','指标与保存PNG')]):card(s,.7+i*3.15,2.1,2.95,3.15,title,body)
    text(s,.85,5.8,11.5,.8,'真实含噪输入：取消“模拟加噪”；没有干净参考图时，不显示PSNR/SSIM。',20)
    s=slide('结论与边界：结果成立在哪里？')
    card(s,.7,1.9,5.8,3.9,'本次完成','两套独立实现与训练\n传统基线、统一测试、原始记录\n可运行Demo与可复现项目\n源码、权重、图表及报告')
    card(s,6.75,1.9,5.8,3.9,'尚未覆盖','单随机种子、20张验证图\n仅缩放灰度与合成噪声\n真实相机噪声和细纹理\n多种子、原尺寸及消融实验')
    text(s,.8,6.12,11.7,.65,'参考：Zhang et al., TIP 2017（DnCNN）；Arbelaez et al., TPAMI 2011（BSDS500）',14,muted)
    for s in prs.slides:
        s.notes_slide.notes_text_frame.text='基于results中的真实实验结果汇报。讲解前请阅读docs/研究报告.md和汇报提纲.md；建议分工不等于实际贡献。'
    target=ROOT/'docs'/'期末汇报.pptx';prs.save(target);print(target)

if __name__=='__main__':run()
