"""Fixed test protocol. Per-image evidence and timing, with no test-set tuning."""
import argparse
import csv
import json
import time
import hashlib
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from .data import ROOT, config, images, noisy, baseline
from .models import backend, predict

def metrics(clean, result):
    if clean.shape != result.shape or min(clean.shape)<7:
        raise ValueError('Metric inputs must match and be at least 7x7')
    return {'psnr':float(peak_signal_noise_ratio(clean,result,data_range=1)),
            'ssim':float(structural_similarity(clean,result,data_range=1))}

def run(method, device='cpu'):
    cfg = config()
    out = ROOT/'results'/method
    out.mkdir(parents=True,exist_ok=True)
    neural = method in ('pytorch','jittor')
    model = backend(method,cfg,device,ROOT/'checkpoints'/(method+'.npz')) if neural else None
    data = images('test', cfg['max_side'])
    rows = []
    for sigma in cfg['sigmas']:
        for i,(name,clean) in enumerate(data):
            x = noisy(clean,sigma,cfg['seed']+100000+sigma*1000+i)
            fn = (lambda:predict(model,x)) if neural else (lambda:baseline(x,method,sigma))
            # Warm up per shape; end-to-end time includes input/output transfers and clipping.
            result = fn()
            if model: model.sync()
            times = []
            for _ in range(cfg['timing_repeats']):
                tick = time.perf_counter()
                result = fn()
                if model: model.sync()
                times.append((time.perf_counter()-tick)*1000)
            row = dict(image=name,sigma=sigma,method=method,device=device if neural else 'cpu',
                       height=clean.shape[0],width=clean.shape[1],milliseconds=float(np.median(times)),
                       **metrics(clean,result))
            rows.append(row)
            if i < 3:
                target=out/'examples';target.mkdir(exist_ok=True)
                Image.fromarray(np.rint(result*255).astype('uint8')).save(target/(name+'_'+str(sigma)+'.png'))
                original=ROOT/'results'/'inputs';original.mkdir(exist_ok=True)
                Image.fromarray(np.rint(clean*255).astype('uint8')).save(original/(name+'_clean.png'))
                Image.fromarray(np.rint(x*255).astype('uint8')).save(original/(name+'_'+str(sigma)+'.png'))
            if (i+1)%50==0: print(method,sigma,i+1,'/',len(data),flush=True)
    with (out/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for sigma in cfg['sigmas']:
        group=[r for r in rows if r['sigma']==sigma]
        summary.append(dict(method=method,sigma=sigma,n=len(group),device=group[0]['device'],
                            **{key:float(np.mean([r[key] for r in group])) for key in ('psnr','ssim','milliseconds')}))
    (out/'evaluation.json').write_text(json.dumps(dict(config=cfg,summary=summary,
        data_manifest_sha256=hashlib.sha256((ROOT/'results/data_manifest.json').read_bytes()).hexdigest(),
        checkpoint_sha256=hashlib.sha256((ROOT/'checkpoints'/(method+'.npz')).read_bytes()).hexdigest() if neural else None,
        protocol='BSDS500 official test, grayscale, max side 256; clipped AWGN; full-image metrics; mean of per-image metrics; median of 3 warmed end-to-end timings per image; first 3 sorted images used for figures.'),indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['noisy','mean','median','nlm','pytorch','jittor'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();run(a.method,a.device)
