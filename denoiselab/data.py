"""Dataset provenance, fixed image splits and shared NumPy noise protocol."""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = 'https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz'

def config():
    return json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))

def read_image(path, max_side=256):
    with Image.open(path) as im:
        im = im.convert('L')
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float32) / 255.0

def prepare():
    base = ROOT / 'data'
    base.mkdir(exist_ok=True)
    archive = base / 'BSR_bsds500.tgz'
    if not archive.exists():
        partial = archive.with_suffix('.partial')
        print('Downloading official BSDS500...', flush=True)
        urllib.request.urlretrieve(DATA_URL, partial)
        partial.replace(archive)
    manifest = {'source': DATA_URL, 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                'purpose': 'Official images reused for grayscale synthetic Gaussian denoising; not segmentation benchmarking.',
                'splits': {}}
    # Extract only regular JPEG images, never archive paths or links.
    with tarfile.open(archive) as tf:
        for split in ('train', 'val', 'test'):
            dest = base / split
            dest.mkdir(exist_ok=True)
            members = sorted((m for m in tf.getmembers() if m.isfile() and
                              '/images/' + split + '/' in m.name and m.name.endswith('.jpg')), key=lambda m:m.name)
            for member in members:
                (dest / Path(member.name).name).write_bytes(tf.extractfile(member).read())
            manifest['splits'][split] = [
                {'file': str(p.relative_to(ROOT)).replace('\\', '/'),
                 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                 'pixel_sha256': hashlib.sha256(read_image(p).tobytes()).hexdigest()}
                for p in sorted(dest.glob('*.jpg'))]
    assert [len(manifest['splits'][s]) for s in ('train','val','test')] == [200,100,200]
    for key in ('sha256', 'pixel_sha256'):
        sets = [set(x[key] for x in manifest['splits'][s]) for s in ('train','val','test')]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), 'Cross-split duplicates'
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/data_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print({s:len(v) for s,v in manifest['splits'].items()}, flush=True)

def images(split, max_side=256, limit=None):
    files = sorted((ROOT / 'data' / split).glob('*.jpg'))
    if not files:
        raise FileNotFoundError('Dataset missing. Run python -m denoiselab.data')
    return [(p.stem, read_image(p, max_side)) for p in files[:limit]]

def noisy(clean, sigma, seed):
    if not np.isfinite(sigma) or sigma < 0 or sigma > 100:
        raise ValueError('sigma must be finite and in [0,100] on the 0-255 scale')
    rng = np.random.RandomState(seed)
    return np.clip(clean + rng.normal(0, sigma / 255.0, clean.shape), 0, 1).astype('float32')

def epoch_patches(clean_images, cfg, epoch):
    rng = np.random.RandomState(cfg['seed'] + epoch)
    size = cfg['patch_size']
    clean = []
    for _ in range(cfg['patches_per_epoch']):
        im = clean_images[rng.randint(len(clean_images))][1]
        y, x = rng.randint(im.shape[0]-size+1), rng.randint(im.shape[1]-size+1)
        patch = im[y:y+size, x:x+size]
        patch = np.rot90(patch, rng.randint(4))
        if rng.rand() < 0.5:
            patch = np.fliplr(patch)
        clean.append(patch)
    clean = np.asarray(clean, dtype='float32')[:, None]
    sigma = rng.choice(cfg['sigmas'], len(clean)).astype('float32')[:,None,None,None] / 255.0
    inputs = np.clip(clean + rng.normal(size=clean.shape).astype('float32') * sigma, 0, 1)
    return inputs, clean

def baseline(a, method, sigma):
    if method == 'noisy': return a.copy()
    if method == 'mean': return cv2.blur(a, (3,3), borderType=cv2.BORDER_REFLECT_101)
    if method == 'median': return cv2.medianBlur(a, 3)
    if method == 'nlm':
        # OpenCV NLM accepts uint8; quantization is part of this baseline.
        return cv2.fastNlMeansDenoising(np.rint(a*255).astype('uint8'), None,
                                       h=0.8*sigma, templateWindowSize=7, searchWindowSize=21).astype('float32')/255
    raise ValueError('Unknown baseline: ' + method)

if __name__ == '__main__':
    prepare()
