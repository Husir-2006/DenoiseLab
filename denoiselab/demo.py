"""Local Tkinter demo. Real noisy input never receives full-reference scores."""
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
from PIL import Image,ImageTk
from .data import ROOT,config,read_image,noisy,baseline
from .models import backend,predict
from .evaluate import metrics
import time

def process(clean_or_noisy,method,sigma,simulated=True,device='cpu',models=None):
    cfg=config()
    source=noisy(clean_or_noisy,sigma,cfg['seed']) if simulated else clean_or_noisy.copy()
    models={} if models is None else models
    if method in ('pytorch','jittor'):
        key=(method,device)
        if key not in models:
            path=ROOT/'checkpoints'/(method+'.npz')
            if not path.exists(): raise FileNotFoundError('缺少模型，请先运行对应框架的训练命令。')
            models[key]=backend(method,cfg,device,path)
        model=models[key]
        predict(model,source);model.sync()
        start=time.perf_counter();output=predict(model,source);model.sync()
    else:
        start=time.perf_counter();output=baseline(source,method,sigma)
    elapsed=(time.perf_counter()-start)*1000
    scores=metrics(clean_or_noisy,output) if simulated else None
    return source,output,scores,elapsed

class App:
    def __init__(self,root):
        self.root=root;root.title('DenoiseLab · 双框架图像去噪实验室');root.geometry('1120x650')
        self.original=None;self.output=None;self.models={};self.photos=[]
        ttk.Label(root,text='DenoiseLab / 图像去噪实验室',font=('Microsoft YaHei',22,'bold')).pack(anchor='w',padx=24,pady=18)
        ttk.Label(root,text='成员A · 成员B · 成员C · 成员D    |    数字图像处理课程大作业').pack(anchor='w',padx=24)
        controls=ttk.Frame(root);controls.pack(fill='x',padx=24,pady=20)
        self.load_button=ttk.Button(controls,text='打开图片',command=self.load);self.load_button.pack(side='left',padx=4)
        self.method=tk.StringVar(value='pytorch')
        ttk.Combobox(controls,textvariable=self.method,values=['pytorch','jittor','mean','median','nlm'],state='readonly',width=12).pack(side='left',padx=8)
        self.device=tk.StringVar(value='cpu')
        ttk.Combobox(controls,textvariable=self.device,values=['cpu','cuda'],state='readonly',width=6).pack(side='left',padx=8)
        ttk.Label(controls,text='噪声 σ').pack(side='left')
        self.sigma=tk.StringVar(value='25');ttk.Combobox(controls,textvariable=self.sigma,values=['15','25','50'],state='readonly',width=5).pack(side='left',padx=8)
        self.simulated=tk.BooleanVar(value=True)
        ttk.Checkbutton(controls,text='原图模拟加噪（可计算指标）',variable=self.simulated).pack(side='left',padx=8)
        self.button=ttk.Button(controls,text='开始去噪',command=self.run);self.button.pack(side='left',padx=8)
        ttk.Button(controls,text='保存结果',command=self.save).pack(side='left',padx=4)
        area=ttk.Frame(root);area.pack(fill='both',expand=True,padx=24)
        self.panels=[]
        for title in ['载入图像','实际输入','去噪结果']:
            frame=ttk.LabelFrame(area,text=title);frame.pack(side='left',fill='both',expand=True,padx=5)
            label=ttk.Label(frame,anchor='center');label.pack(fill='both',expand=True);self.panels.append(label)
        self.status=tk.StringVar(value='加载一张图片开始。最长边缩放为256像素；真实含噪图片请取消模拟加噪。')
        ttk.Label(root,textvariable=self.status,wraplength=1060).pack(fill='x',padx=24,pady=20)
    def show(self,arrays):
        self.photos=[]
        for label,a in zip(self.panels,arrays):
            if a is None: label.configure(image='');continue
            im=Image.fromarray(np.rint(a*255).astype('uint8'));im.thumbnail((330,350))
            photo=ImageTk.PhotoImage(im);self.photos.append(photo);label.configure(image=photo)
    def load(self):
        path=filedialog.askopenfilename(filetypes=[('图片','*.png *.jpg *.jpeg *.bmp'),('所有文件','*.*')])
        if not path:return
        try:
            self.original=read_image(path);self.output=None;self.show([self.original,None,None]);self.status.set('图片已加载。选择算法后开始去噪。')
        except Exception as e:messagebox.showerror('无法读取',str(e))
    def run(self):
        if self.original is None:messagebox.showinfo('提示','请先打开图片。');return
        self.button.configure(state='disabled');self.load_button.configure(state='disabled');self.status.set('正在处理，首次使用 Jittor 可能需要编译，请稍候…')
        args=(self.original.copy(),self.method.get(),float(self.sigma.get()),self.simulated.get(),self.device.get(),self.models)
        def worker():
            try:
                result=process(*args)
                self.root.after(0,lambda:self.done(result,args[1]))
            except Exception as e:
                msg=str(e);self.root.after(0,lambda:self.error(msg))
        threading.Thread(target=worker,daemon=True).start()
    def done(self,result,method):
        source,self.output,scores,elapsed=result;self.show([self.original,source,self.output])
        text=('PSNR %.2f dB / SSIM %.4f'%(scores['psnr'],scores['ssim'])) if scores else '真实含噪输入：无干净参考图，不计算 PSNR/SSIM'
        self.status.set('%s | %s | 本次处理 %.2f ms'%(method,text,elapsed));self.button.configure(state='normal');self.load_button.configure(state='normal')
    def error(self,msg):
        self.status.set('处理失败：'+msg);self.button.configure(state='normal');self.load_button.configure(state='normal');messagebox.showerror('处理失败',msg)
    def save(self):
        if self.output is None:return
        path=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png')])
        if path:Image.fromarray(np.rint(self.output*255).astype('uint8')).save(path)

if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
