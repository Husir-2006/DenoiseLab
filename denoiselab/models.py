"""Two independent network definitions sharing only NumPy initial parameters."""
import os
from pathlib import Path
import numpy as np

def initial_weights(channels=24, depth=5, seed=1337):
    rng = np.random.RandomState(seed)
    weights = {}
    for i in range(depth):
        ni = 1 if i == 0 else channels
        no = 1 if i == depth-1 else channels
        w = rng.normal(0, np.sqrt(2.0/(ni*9)), (no,ni,3,3)).astype('float32')
        if i == depth-1: w *= 0.1
        weights['w'+str(i)] = w
        weights['b'+str(i)] = np.zeros(no, dtype='float32')
    return weights

def configure_jittor():
    # Jittor compilation caches stay inside the project, not the user's home.
    runtime = Path(__file__).resolve().parents[1] / '.runtime'
    runtime.mkdir(exist_ok=True)
    os.environ.setdefault('JITTOR_HOME', str(runtime))
    os.environ.setdefault('DISABLE_MULTIPROCESSING', '1')
    # This convolution-only model does not need the optional cuTT transpose library.
    os.environ.setdefault('use_cutt', '0')
    if os.name == 'nt':
        # Enabled by scripts/localize_jittor_cache.py; avoids MSVC MAX_PATH.
        os.environ.setdefault('DENOISELAB_JITTOR_CACHE', str(runtime / 'build1385'))
        # MSVC uses TEMP for intermediate objects; keep these project-local too.
        scratch = runtime / 'tmp'
        scratch.mkdir(exist_ok=True)
        os.environ['TEMP'] = str(scratch)
        os.environ['TMP'] = str(scratch)

class TorchBackend:
    name = 'pytorch'
    def __init__(self, cfg, device='cpu', weights=None):
        import torch
        from torch import nn
        self.lib = torch
        self.device = device
        torch.set_num_threads(4)
        torch.manual_seed(cfg['seed'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Conv2d(1 if i==0 else cfg['channels'],
                    1 if i==cfg['depth']-1 else cfg['channels'], 3, padding=1) for i in range(cfg['depth'])])
            def forward(self, x):
                for layer in self.layers[:-1]: x = torch.relu(layer(x))
                return self.layers[-1](x)
        self.net = Network().to(device)
        self.set_weights(weights if weights is not None else initial_weights(cfg['channels'],cfg['depth'],cfg['seed']))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg['learning_rate'], eps=1e-8)
        self.version = torch.__version__
    def set_weights(self, weights):
        with self.lib.no_grad():
            for i,layer in enumerate(self.net.layers):
                layer.weight.copy_(self.lib.from_numpy(weights['w'+str(i)]).to(self.device))
                layer.bias.copy_(self.lib.from_numpy(weights['b'+str(i)]).to(self.device))
    def weights(self):
        return {k+str(i):p.detach().cpu().numpy().copy() for i,l in enumerate(self.net.layers)
                for k,p in [('w',l.weight),('b',l.bias)]}
    def train_step(self, x, clean):
        self.net.train()
        tx,tc = [self.lib.from_numpy(a).to(self.device) for a in (x,clean)]
        self.optimizer.zero_grad()
        loss = ((self.net(tx) - (tx-tc))**2).mean()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu())
    def residual(self, x):
        self.net.eval()
        with self.lib.no_grad(): return self.net(self.lib.from_numpy(x).to(self.device)).cpu().numpy()
    def sync(self):
        if self.device == 'cuda': self.lib.cuda.synchronize()

class JittorBackend:
    name = 'jittor'
    def __init__(self, cfg, device='cpu', weights=None):
        configure_jittor()
        import jittor as jt
        from jittor import nn
        self.lib = jt
        self.device = device
        jt.flags.use_cuda = int(device == 'cuda')
        jt.set_global_seed(cfg['seed'])
        class Network(nn.Module):
            def __init__(self):
                self.layers = nn.Sequential(*[nn.Conv(1 if i==0 else cfg['channels'],
                    1 if i==cfg['depth']-1 else cfg['channels'], 3, padding=1) for i in range(cfg['depth'])])
            def execute(self, x):
                for i in range(cfg['depth']-1): x = nn.relu(self.layers[i](x))
                return self.layers[cfg['depth']-1](x)
        self.net = Network()
        self.depth = cfg['depth']
        self.set_weights(weights if weights is not None else initial_weights(cfg['channels'],cfg['depth'],cfg['seed']))
        # Jittor Adam places epsilon before bias correction; AdamW with zero
        # decay matches torch.optim.Adam's corrected second-moment denominator.
        self.optimizer = jt.optim.AdamW(self.net.parameters(), lr=cfg['learning_rate'], eps=1e-8, weight_decay=0)
        self.version = jt.__version__
    def set_weights(self, weights):
        for i in range(self.depth):
            self.net.layers[i].weight.assign(weights['w'+str(i)])
            self.net.layers[i].bias.assign(weights['b'+str(i)])
    def weights(self):
        return {k+str(i):p.numpy().copy() for i in range(self.depth)
                for k,p in [('w',self.net.layers[i].weight),('b',self.net.layers[i].bias)]}
    def train_step(self, x, clean):
        self.lib.flags.use_cuda = int(self.device == 'cuda')
        self.net.train()
        tx,tc = self.lib.array(x),self.lib.array(clean)
        loss = ((self.net(tx) - (tx-tc))**2).mean()
        self.optimizer.step(loss)
        return float(loss.numpy().reshape(-1)[0])
    def residual(self, x):
        self.lib.flags.use_cuda = int(self.device == 'cuda')
        self.net.eval()
        with self.lib.no_grad(): return self.net(self.lib.array(x)).numpy()
    def sync(self):
        self.lib.sync_all(True)

def backend(name, cfg, device='cpu', checkpoint=None):
    weights = None
    if checkpoint is not None:
        with np.load(checkpoint, allow_pickle=False) as z: weights = dict(z)
    if name == 'pytorch': return TorchBackend(cfg,device,weights)
    if name == 'jittor': return JittorBackend(cfg,device,weights)
    raise ValueError(name)

def predict(model, a):
    return np.clip(a-model.residual(np.ascontiguousarray(a[None,None],dtype='float32'))[0,0],0,1)
