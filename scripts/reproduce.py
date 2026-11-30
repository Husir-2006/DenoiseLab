"""Fail-fast reproduction of the public protocol from the repository root."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--documents',action='store_true',help='Generate Chinese PDF/PPTX; requires document dependencies and a CJK TrueType font.')
    a=p.parse_args()
    commands=[['-m','unittest','discover','-s','tests','-v'],['-m','denoiselab.environment'],
              ['-m','denoiselab.data'],['-m','denoiselab.parity']]
    for framework in ['pytorch','jittor']:
        commands.append(['-m','denoiselab.train','--framework',framework,'--device',a.device])
    for method in ['noisy','mean','median','nlm','pytorch','jittor']:
        commands.append(['-m','denoiselab.evaluate','--method',method,'--device',a.device if method in ['pytorch','jittor'] else 'cpu'])
    commands.append(['scripts/verify_delivery.py'])
    if a.documents:commands.extend([['-m','denoiselab.report'],['-m','denoiselab.slides']])
    for i,command in enumerate(commands,1):
        print('[%d/%d] python %s'%(i,len(commands),' '.join(command)),flush=True)
        subprocess.run([sys.executable]+command,cwd=ROOT,check=True)
    print('Completed. See checkpoints/, results/, and optionally docs/.')

if __name__=='__main__':main()
