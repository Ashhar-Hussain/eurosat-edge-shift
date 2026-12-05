# CPU check (subset, 2 epochs, 64 x 64): does clipping standardised inputs at +-4 SD stop the 13-band INT8 accuracy loss?
# Usage: python scripts/clip_check_cpu.py <folder with EuroSAT tifs and split files>
import os, time, json, copy, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, rasterio
from torchvision.models import MobileNet_V2_Weights
from torchvision.models.quantization import mobilenet_v2
torch.set_num_threads(2)
import sys
ROOT = sys.argv[1] if len(sys.argv) > 1 else 'eurosat_data'   # unzipped EuroSATallBands.zip plus the three spatial split files
TIF = f'{ROOT}/ds/images/remote_sensing/otherDatasets/sentinel_2/tif'
reg = {}
for f, r in [('eurosat-spatial-train.txt', 'west'), ('eurosat-spatial-val.txt', 'central'), ('eurosat-spatial-test.txt', 'east')]:
    for line in open(f'{ROOT}/{f}'):
        reg[line.strip().replace('.jpg', '.tif')] = r
names = sorted(reg); classes = sorted({n.split('_')[0] for n in names})
rng = np.random.default_rng(0)
y_all = np.array([classes.index(n.split('_')[0]) for n in names]); r_all = np.array([reg[n] for n in names])
home = np.zeros(len(names), bool)
for c in range(len(classes)):
    idx = np.where((r_all == 'west') & (y_all == c))[0]; rng.shuffle(idx); home[idx[:int(round(0.15 * len(idx)))]] = True
train_m = (r_all == 'west') & ~home
def pick(mask, n):
    idx = np.where(mask)[0]; return rng.choice(idx, min(n, len(idx)), replace=False)
sel = {'train': pick(train_m, 3000), 'home': pick(home, 600), 'central': pick(r_all == 'central', 600), 'east': pick(r_all == 'east', 600)}
def load(idx):
    X = np.empty((len(idx), 13, 64, 64), np.float32)
    for k, i in enumerate(idx):
        n = names[i]
        with rasterio.open(f'{TIF}/{n.split("_")[0]}/{n}') as s: X[k] = np.minimum(s.read(), 32767)
    return torch.from_numpy(X), y_all[idx]
t0 = time.time()
data = {k: load(v) for k, v in sel.items()}
print('loaded', {k: len(v[1]) for k, v in data.items()}, f'{time.time()-t0:.0f}s', flush=True)
Xtr, ytr = data['train']
mean = Xtr.mean((0, 2, 3)).view(1, -1, 1, 1); std = Xtr.std((0, 2, 3)).view(1, -1, 1, 1) + 1e-6
z = (Xtr - mean) / std
zabs = z.abs().permute(1, 0, 2, 3).reshape(13, -1)
stats = {'band_max_abs_z': [round(float(v), 1) for v in zabs.max(1).values],
         'band_p9999_abs_z': [round(float(np.percentile(v.numpy(), 99.99)), 1) for v in zabs],
         'share_abs_z_gt4': [round(float((v > 4).float().mean()) * 100, 3) for v in zabs]}
print(json.dumps(stats), flush=True)

def prep(x, clamp, train=False):
    x = (x - mean) / std
    if clamp: x = x.clamp(-clamp, clamp)
    if train:
        if np.random.rand() < .5: x = x.flip(3)
        if np.random.rand() < .5: x = x.flip(2)
        x = torch.rot90(x, int(np.random.randint(4)), (2, 3))
    return x
def make():
    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1, quantize=False)
    c = m.features[0][0]; new = nn.Conv2d(13, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False)
    with torch.no_grad(): new.weight.copy_(c.weight.mean(1, keepdim=True).repeat(1, 13, 1, 1) * 3 / 13)
    m.features[0][0] = new; m.classifier[1] = nn.Linear(m.last_channel, len(classes)); return m
def train(clamp, epochs=2, bs=64, seed=0):
    torch.manual_seed(seed); np.random.seed(seed); m = make()
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    steps = epochs * ((len(ytr) + bs - 1) // bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.15)
    yt = torch.as_tensor(ytr); m.train()
    for ep in range(epochs):
        perm = torch.randperm(len(yt))
        for k in range(0, len(yt), bs):
            i = perm[k:k+bs]; loss = F.cross_entropy(m(prep(Xtr[i], clamp, True)), yt[i], label_smoothing=.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        print(f'  clamp={clamp} epoch {ep+1} loss {loss.item():.3f} {time.time()-t0:.0f}s', flush=True)
    return m.eval()
def quant(m, clamp):
    q = copy.deepcopy(m).eval(); q.fuse_model(is_qat=False); torch.backends.quantized.engine = 'x86'
    q.qconfig = torch.ao.quantization.get_default_qconfig('x86'); torch.ao.quantization.prepare(q, inplace=True)
    cal = Xtr[torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:24*64]]
    with torch.no_grad():
        for k in range(24): q(prep(cal[k*64:(k+1)*64], clamp))
    torch.ao.quantization.convert(q, inplace=True); return q
@torch.no_grad()
def pred(m, X, clamp): return torch.cat([m(prep(X[k:k+200], clamp)).argmax(1) for k in range(0, len(X), 200)]).numpy()
out = {'stats': stats, 'runs': []}
for train_clamp, eval_clamps in [(None, [None, 4.0]), (4.0, [4.0])]:
    m = train(train_clamp)
    for ec in eval_clamps:
        q = quant(m, ec); row = {'train_clamp': train_clamp, 'eval_clamp': ec}
        for k in ['home', 'central', 'east']:
            X, y = data[k]; a = pred(m, X, ec); b = pred(q, X, ec)
            row[k] = {'fp32_acc': round(float((a == y).mean()), 3), 'int8_acc': round(float((b == y).mean()), 3), 'flip': round(float((a != b).mean()), 3)}
        out['runs'].append(row); print(json.dumps(row), flush=True)
json.dump(out, open('results/clip_check_cpu.json', 'w'), indent=1)
print('done', f'{time.time()-t0:.0f}s')
