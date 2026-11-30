"""Record package/runtime versions without user names, home paths or host names."""
import importlib.metadata
import json
import platform
import subprocess
from .data import ROOT

def capture():
    packages={}
    for name in ['numpy','Pillow','opencv-python','scikit-image','matplotlib','torch','jittor','reportlab','python-pptx']:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    gpu='CPU / no NVIDIA GPU detected'
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True,stderr=subprocess.DEVNULL,timeout=10).strip()
    except (OSError,subprocess.SubprocessError):pass
    record=dict(python=platform.python_version(),platform=platform.platform(),packages=packages,gpu=gpu,
                runtime_note='Package versions and detected GPU describe this run; CUDA/cuDNN versions and compiler targets may differ between frameworks. Compare timing within the recorded deployment conditions.')
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/environment.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record

if __name__=='__main__':print(json.dumps(capture(),indent=2))
