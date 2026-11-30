"""Headless-window construction and trained-model output binding smoke test."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tkinter as tk
from denoiselab.demo import App,process
from denoiselab.data import ROOT,read_image

root=tk.Tk();root.withdraw()
try:
    app=App(root)
    sample=sorted((ROOT/'results/inputs').glob('*_clean.png'))[0]
    app.original=read_image(sample)
    result=process(app.original,'pytorch',25,True,'cpu',app.models)
    app.done(result,'pytorch');root.update_idletasks()
    assert app.output.shape==app.original.shape
    assert 'PSNR' in app.status.get() and len(app.photos)==3
    result=process(app.original,'mean',25,False,'cpu',app.models)
    app.done(result,'mean');root.update_idletasks()
    assert result[2] is None and '无干净参考图' in app.status.get()
    print('PASS: three-panel binding, trained-model inference, real-input metric suppression.')
finally:root.destroy()
