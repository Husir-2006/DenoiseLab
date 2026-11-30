"""Forward and one-step SGD numerical audit using identical weights and inputs."""
import json
import numpy as np
from .data import ROOT,config
from .models import backend

def run(device='cpu'):
    cfg=config();rng=np.random.RandomState(81)
    x=rng.rand(2,1,17,19).astype('float32')
    a=backend('pytorch',cfg,device);b=backend('jittor',cfg,device)
    ya,yb=a.residual(x),b.residual(x)
    error=float(np.max(np.abs(ya-yb)))
    np.testing.assert_allclose(ya,yb,atol=2e-5,rtol=2e-4)
    # Check training/backprop through a common simple SGD step, avoiding Adam implementation differences.
    import torch
    import jittor as jt
    ta=torch.from_numpy(x).to(device);a.net.train();b.net.train()
    opt_a=torch.optim.SGD(a.net.parameters(),lr=0.001)
    opt_b=jt.optim.SGD(b.net.parameters(),lr=0.001)
    opt_a.zero_grad();la=(a.net(ta)**2).mean();la.backward();opt_a.step()
    lb=(b.net(jt.array(x))**2).mean();opt_b.step(lb);b.sync()
    wa,wb=a.weights(),b.weights()
    weight_error=max(float(np.max(np.abs(wa[k]-wb[k]))) for k in wa)
    for key in wa:np.testing.assert_allclose(wa[key],wb[key],atol=2e-5,rtol=2e-4)
    c=backend('pytorch',cfg,device);d=backend('jittor',cfg,device)
    c.train_step(x,x);d.train_step(x,x);d.sync()
    wc,wd=c.weights(),d.weights()
    adam_error=max(float(np.max(np.abs(wc[k]-wd[k]))) for k in wc)
    for key in wc:np.testing.assert_allclose(wc[key],wd[key],atol=2e-5,rtol=2e-4)
    result=dict(device=device,max_forward_abs_error=error,max_sgd_weight_abs_error=weight_error,
                max_adam_weight_abs_error=adam_error,
                parameters=sum(v.size for v in wa.values()),pytorch=a.version,jittor=b.version,
                note='Same initial weights and input, untrained residual output and one SGD update; independent Adam training may diverge numerically.')
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/parity.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (ROOT/'results'/('parity_'+device+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(parser.parse_args().device)
