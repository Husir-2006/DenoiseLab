"""Check that the delivered evidence belongs to the current models and protocol."""
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))
manifest=json.loads((root/'results/data_manifest.json').read_text())
digest=hashlib.sha256((root/'results/data_manifest.json').read_bytes()).hexdigest()
test_ids={Path(x['file']).stem for x in manifest['splits']['test']}
for key in ['sha256','pixel_sha256']:
    sets=[{r[key] for r in manifest['splits'][s]} for s in ['train','val','test']]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
for method in ['noisy','mean','median','nlm','pytorch','jittor']:
    summary=json.loads((root/'results'/method/'evaluation.json').read_text())
    assert summary['config']==cfg and summary['data_manifest_sha256']==digest,method
    with (root/'results'/method/'per_image.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(test_ids)*len(cfg['sigmas']),method
    for sigma in cfg['sigmas']:
        group=[r for r in rows if int(r['sigma'])==sigma]
        assert len(group)==len(test_ids) and {r['image'] for r in group}==test_ids,method
        record=next(r for r in summary['summary'] if r['sigma']==sigma)
        for metric in ['psnr','ssim','milliseconds']:
            average=sum(float(r[metric]) for r in group)/len(group)
            assert abs(average-record[metric])<1e-8,(method,metric)
        assert all(0<=float(r['ssim'])<=1 and float(r['milliseconds'])>=0 for r in group)
    if method in ['pytorch','jittor']:
        weight=hashlib.sha256((root/'checkpoints'/(method+'.npz')).read_bytes()).hexdigest()
        assert weight==summary['checkpoint_sha256']
        history=json.loads((root/'results'/method/'training.json').read_text())
        assert history['config']==cfg and len(history['history'])==cfg['epochs']
        assert history['best_epoch']==max(history['history'],key=lambda x:x['val_psnr'])['epoch']
print('PASS: %d per-image rows; all split/config/checkpoint hashes; aggregate metrics; %d-epoch logs.'%(6*len(test_ids)*len(cfg['sigmas']),cfg['epochs']))
