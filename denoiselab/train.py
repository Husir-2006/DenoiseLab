"""Train one framework; never consult the test set for checkpoint selection."""
import argparse
import json
import platform
import time
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from .data import ROOT, config, images, epoch_patches, noisy
from .models import backend, predict

def run(name, device):
    cfg = config()
    train = images('train', cfg['max_side'])
    val = images('val', cfg['max_side'], cfg['validation_images'])
    model = backend(name,cfg,device)
    out = ROOT / 'results' / name
    out.mkdir(parents=True,exist_ok=True)
    checkpoints = ROOT / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    history = []
    best = -float('inf')
    started = time.perf_counter()
    for epoch in range(cfg['epochs']):
        x,y = epoch_patches(train,cfg,epoch)
        losses = []
        model.sync()
        tick = time.perf_counter()
        for j in range(0,len(x),cfg['batch_size']):
            losses.append(model.train_step(x[j:j+cfg['batch_size']],y[j:j+cfg['batch_size']]))
        model.sync()
        seconds = time.perf_counter()-tick
        scores = [peak_signal_noise_ratio(a,predict(model,noisy(a,cfg['validation_sigma'],cfg['seed']+10000+i)),data_range=1)
                  for i,(_,a) in enumerate(val)]
        score = float(np.mean(scores))
        if score > best:
            best = score
            np.savez_compressed(checkpoints / (name+'.npz'), **model.weights())
        row = dict(epoch=epoch+1,loss=float(np.mean(losses)),val_psnr=score,train_seconds=seconds)
        history.append(row)
        print(name,json.dumps(row),flush=True)
        result = dict(framework=name,version=model.version,device=device,platform=platform.platform(),
                      python=platform.python_version(),config=cfg,history=history,best_val_psnr=best,
                      best_epoch=max(history,key=lambda r:r['val_psnr'])['epoch'],
                      total_elapsed_seconds=time.perf_counter()-started,
                      timing_note='Epoch training includes per-step loss synchronization; first epoch includes JIT/runtime warmup. Validation and data preparation excluded from train_seconds.')
        (out / 'training.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--framework',choices=['pytorch','jittor'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=p.parse_args()
    run(args.framework,args.device)
