# CPU check of post-training INT8 (PTQ) against quantization-aware training (QAT): 13 bands, seed 0 (SEEDS=1,2 for more), the
# notebook's settings (10 epochs at 128 x 128, then 3 QAT epochs with batches of 128, run in two halves with
# gradient accumulation). Saves a checkpoint every 20 batches and resumes after an interruption; the test sets
# are memory-mapped from disk, so the whole run fits in about 8 GB of RAM.
# Usage: python scripts/qat_cpu_check.py <folder with the EuroSAT tifs and split files> <work folder>
import os, sys, time, json, glob, gc
import torch
torch.set_num_threads(int(os.environ.get('THREADS', '2')))
SMOKE = os.environ.get('SMOKE') == '1'
WORK = sys.argv[2] if len(sys.argv) > 2 else 'qat_cpu_work'
os.makedirs(WORK, exist_ok=True)


import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

DATA = sys.argv[1] if len(sys.argv) > 1 else 'eurosat_data'   # unzipped EuroSATallBands.zip plus the three spatial split files
os.makedirs(DATA, exist_ok=True)
t0 = time.time()
TIFS = {os.path.basename(p): p for p in glob.glob(os.path.join(DATA, '**', '*.tif'), recursive=True)}
print(len(TIFS), 'patches extracted in', round(time.time() - t0), 's')

SPLITS = {}
for s, region in [('train', 'west'), ('val', 'central'), ('test', 'east')]:
    for line in open(os.path.join(DATA, f'eurosat-spatial-{s}.txt')):
        name = line.strip().replace('.jpg', '.tif')
        if name in TIFS:
            SPLITS[name] = region
CLASSES = sorted({n.split('_')[0] for n in SPLITS})
print('classes:', CLASSES)

names = sorted(SPLITS)
X = np.empty((len(names), 13, 64, 64), dtype=np.uint16)
lon = np.empty(len(names)); lat = np.empty(len(names))
for k, n in enumerate(names):
    with rasterio.open(TIFS[n]) as src:
        X[k] = src.read()
        b = src.bounds
        lo, la = warp_transform(src.crs, 'EPSG:4326', [(b.left + b.right) / 2], [(b.top + b.bottom) / 2])
        lon[k], lat[k] = lo[0], la[0]
y = np.array([CLASSES.index(n.split('_')[0]) for n in names])
region = np.array([SPLITS[n] for n in names])

# Hold out 15% of the Western patches (stratified by class) as the home test set.
rng = np.random.default_rng(0)
home = np.zeros(len(names), bool)
for c in range(len(CLASSES)):
    idx = np.where((region == 'west') & (y == c))[0]
    rng.shuffle(idx)
    home[idx[:max(1, int(round(0.15 * len(idx))))]] = True
train = (region == 'west') & ~home
SETS = {'home': home, 'central': region == 'central', 'east': region == 'east'}
SUMMARY = {'n_train': int(train.sum()), **{k: int(v.sum()) for k, v in SETS.items()},
           'lon_range': {k: [round(float(lon[m].min()), 1), round(float(lon[m].max()), 1)] for k, m in
                         [('train', train)] + list(SETS.items()) if m.any()},
           'class_counts': {k: np.bincount(y[m], minlength=len(CLASSES)).tolist() for k, m in
                            [('train', train)] + list(SETS.items())},
           'classes': CLASSES}
print(json.dumps(SUMMARY))

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights
from torchvision.models.quantization import mobilenet_v2

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SIZE = 64 if SMOKE else 128
RGB = [3, 2, 1]          # B04, B03, B02 in EuroSAT's 13-band order
CLIP = 4.0               # clip standardised inputs at +-4 SD (see the note at the top)
BANDS = {'all13': list(range(13)), 'rgb': RGB}
np.minimum(X, 32767, out=X)                # clip the rare saturated pixels in place
Xt = torch.from_numpy(X.view(np.int16))   # the same memory read as int16, so the patches are held once (about 2.9 GB)
print(torch.__version__, DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '', os.cpu_count(), 'CPUs')

def band_stats(bands, chunk=512):
    # Per-band mean and SD over the training patches, in chunks so it fits a standard Colab runtime's RAM.
    idx = np.flatnonzero(train)
    s = np.zeros(len(bands)); ss = np.zeros(len(bands)); n = 0
    for i in range(0, len(idx), chunk):
        sub = X[idx[i:i + chunk]][:, bands].astype(np.float64)
        s += sub.sum((0, 2, 3)); ss += (sub ** 2).sum((0, 2, 3)); n += sub.shape[0] * sub.shape[2] * sub.shape[3]
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0))
    return (torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1), torch.tensor(std + 1e-6, dtype=torch.float32).view(1, -1, 1, 1))

class OnDisk:
    """A memory-mapped array that hands out torch tensors (batches are copied into RAM, the rest stays on disk)."""
    def __init__(self, arr):
        self.arr, self.shape = arr, arr.shape
    def __len__(self):
        return len(self.arr)
    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            idx = idx.numpy()
        return torch.from_numpy(np.ascontiguousarray(self.arr[idx]))
    def to(self, device):
        return self

def take(mask, bands):
    # One copy of the selected patches and bands (indexing twice would make a second, temporary copy).
    rows = torch.from_numpy(np.flatnonzero(mask))
    return Xt[rows] if len(bands) == Xt.shape[1] else Xt[rows][:, bands]

def prep(xb, stats, train_mode):
    mean, std = stats
    x = ((xb.float() - mean.to(xb.device)) / std.to(xb.device)).clamp(-CLIP, CLIP)
    if train_mode:
        if np.random.rand() < 0.5: x = x.flip(3)
        if np.random.rand() < 0.5: x = x.flip(2)
        x = torch.rot90(x, int(np.random.randint(4)), (2, 3))
    if SIZE != 64:
        x = F.interpolate(x, size=(SIZE, SIZE), mode='bilinear', align_corners=False)
    return x

def make_model(n_bands, n_classes):
    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1, quantize=False)
    conv = m.features[0][0]
    if n_bands != 3:
        new = nn.Conv2d(n_bands, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
        with torch.no_grad():
            new.weight.copy_(conv.weight.mean(1, keepdim=True).repeat(1, n_bands, 1, 1) * 3 / n_bands)
        m.features[0][0] = new
    m.classifier[1] = nn.Linear(m.last_channel, n_classes)
    return m

def train_model(Xb, yb, stats, seed, epochs, bs=128, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    m = make_model(Xb.shape[1], len(CLASSES)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(yb) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    Xd, yd = Xb.to(DEV), torch.as_tensor(yb, device=DEV)
    ck = f'{WORK}/ckpt_train_{Xb.shape[1]}b_s{seed}_e{epochs}.pt'
    start, resume_perm, resume_k = 0, None, 0
    if os.path.exists(ck):                      # resume after an interrupted run (end of epoch or mid-epoch)
        st = torch.load(ck, weights_only=False)
        m.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        torch.set_rng_state(st['rng'])
        if 'np_rng' in st: np.random.set_state(st['np_rng'])
        if 'k' in st: start, resume_perm, resume_k = st['epoch'], st['perm'], st['k']
        else: start = st['epoch'] + 1
        print('resumed training at epoch', start, 'batch offset', resume_k, flush=True)
    def save(ep, extra):
        torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'rng': torch.get_rng_state(), 'np_rng': np.random.get_state(), 'epoch': ep, **extra}, ck + '.tmp')
        os.replace(ck + '.tmp', ck)
    m.train()
    for ep in range(start, epochs):
        print(f'epoch {ep} {time.strftime("%H:%M:%S")}', flush=True)
        if resume_perm is not None: perm, k0, resume_perm = resume_perm, resume_k, None
        else: perm, k0 = torch.randperm(len(yd), device=DEV), 0
        for k in range(k0, len(yd), bs):
            idx = perm[k:k + bs]
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                loss = F.cross_entropy(m(prep(Xd[idx], stats, True)), yd[idx], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            if (k // bs) % 20 == 19 and k + bs < len(yd): save(ep, {'k': k + bs, 'perm': perm})   # mid-epoch checkpoint
        save(ep, {})
    return m.cpu().eval()

def quantize(m, Xcal, stats, batches=24, bs=64):
    q = copy.deepcopy(m).eval()
    q.fuse_model(is_qat=False)
    torch.backends.quantized.engine = 'x86'
    q.qconfig = torch.ao.quantization.get_default_qconfig('x86')
    torch.ao.quantization.prepare(q, inplace=True)
    with torch.no_grad():
        for k in range(batches):
            if k * bs >= len(Xcal): break
            q(prep(Xcal[k * bs:(k + 1) * bs], stats, False))
    torch.ao.quantization.convert(q, inplace=True)
    return q

QAT_ACCUM = int(os.environ.get('QAT_ACCUM', '2'))   # gradient accumulation steps for QAT (fake quantization needs more memory)

def qat(m, Xb, yb, stats, seed, epochs, bs=128, lr=1e-4):
    # Quantization-aware fine-tuning from the trained FP32 model: fake-quantized weights and
    # activations during training, so the network adapts to 8-bit rounding before conversion.
    torch.manual_seed(seed); np.random.seed(seed)
    q = copy.deepcopy(m).train()
    q.fuse_model(is_qat=True)
    torch.backends.quantized.engine = 'x86'
    q.qconfig = torch.ao.quantization.get_default_qat_qconfig('x86')
    torch.ao.quantization.prepare_qat(q, inplace=True)
    q = q.to(DEV)
    opt = torch.optim.AdamW(q.parameters(), lr=lr, weight_decay=1e-4)
    Xd, yd = Xb.to(DEV), torch.as_tensor(yb, device=DEV)
    ck = f'{WORK}/ckpt_qat_{Xb.shape[1]}b_s{seed}_e{epochs}.pt'
    start, resume_perm, resume_k = 0, None, 0
    if os.path.exists(ck):                      # resume after an interrupted run (end of epoch or mid-epoch)
        st = torch.load(ck, weights_only=False)
        q.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['rng'])
        if 'np_rng' in st: np.random.set_state(st['np_rng'])
        if 'k' in st: start, resume_perm, resume_k = st['epoch'], st['perm'], st['k']
        else: start = st['epoch'] + 1
        print('resumed QAT at epoch', start, 'batch offset', resume_k, flush=True)
    def save(ep, extra):
        torch.save({'model': q.state_dict(), 'opt': opt.state_dict(), 'rng': torch.get_rng_state(),
                    'np_rng': np.random.get_state(), 'epoch': ep, **extra}, ck + '.tmp')
        os.replace(ck + '.tmp', ck)
    for ep in range(start, epochs):
        print(f'qat epoch {ep} {time.strftime("%H:%M:%S")}', flush=True)
        if ep >= 1: q.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)          # BN statistics fixed after the first epoch
        if ep >= 1 and ep == epochs - 1: q.apply(torch.ao.quantization.disable_observer)   # ranges fixed for the last epoch
        if resume_perm is not None: perm, k0, resume_perm = resume_perm, resume_k, None
        else: perm, k0 = torch.randperm(len(yd), device=DEV), 0
        for k in range(k0, len(yd), bs):
            idx = perm[k:k + bs]
            opt.zero_grad(set_to_none=True)
            for part in idx.split(max(1, bs // QAT_ACCUM)):   # same batch of 128, run in pieces to fit in RAM
                loss = F.cross_entropy(q(prep(Xd[part], stats, True)), yd[part], label_smoothing=0.05) * len(part) / len(idx)
                loss.backward()
            opt.step()
            if (k // bs) % 20 == 19 and k + bs < len(yd): save(ep, {'k': k + bs, 'perm': perm})   # mid-epoch checkpoint
        save(ep, {})
    q = q.cpu().eval()
    torch.ao.quantization.convert(q, inplace=True)
    return q

@torch.no_grad()
def predict(m, Xb, stats, bs=256, device='cpu'):
    # Class probabilities. INT8 models run on the CPU; an FP32 model can run on the GPU (same result, faster).
    m = m.to(device)
    m(prep(Xb[:8].to(device), stats, False))   # warm-up, so the timing leaves out one-off setup
    probs = []
    t0 = time.perf_counter()
    for k in range(0, len(Xb), bs):
        probs.append(F.softmax(m(prep(Xb[k:k + bs].to(device), stats, False)).float(), 1).cpu())
    ms = (time.perf_counter() - t0) * 1000 / max(1, len(Xb))
    m.cpu()
    return torch.cat(probs).numpy(), ms

@torch.no_grad()
def cpu_ms(m, Xb, stats, n=256, bs=128):
    # CPU time per patch, measured on the first n patches (the deployment-like setting).
    xs = Xb[:n]
    m(prep(xs[:8], stats, False))
    t0 = time.perf_counter()
    for k in range(0, len(xs), bs):
        m(prep(xs[k:k + bs], stats, False))
    return (time.perf_counter() - t0) * 1000 / len(xs)

def size_mb(m):
    torch.save(m.state_dict(), '/tmp/_m.pt')
    return os.path.getsize('/tmp/_m.pt') / 1e6


_train_model = train_model
def train_model(Xb, yb, stats, seed, epochs, **kw):
    path = f'{WORK}/fp32_{Xb.shape[1]}b_s{seed}_e{epochs}.pt'
    if os.path.exists(path):
        m = make_model(Xb.shape[1], len(CLASSES)); m.load_state_dict(torch.load(path)); print('loaded', path, flush=True); return m.eval()
    m = _train_model(Xb, yb, stats, seed, epochs, **kw); torch.save(m.state_dict(), path); print('saved', path, flush=True); return m


from scipy.stats import binomtest

def bal_acc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(len(CLASSES)) if np.any(y == c)]))

def boot(y, a, b, B=1000, seed=0):
    r = np.random.default_rng(seed)
    d_acc, d_bal = [], []
    for _ in range(B):
        i = r.integers(0, len(y), len(y))
        d_acc.append(np.mean(b[i] == y[i]) - np.mean(a[i] == y[i]))
        d_bal.append(bal_acc(y[i], b[i]) - bal_acc(y[i], a[i]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {'delta_acc_ci': q(d_acc), 'delta_bal_acc_ci': q(d_bal)}

BINS = [0.0, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0001]

def compare(y, pa, pb):
    a, b = pa.argmax(1), pb.argmax(1)
    only_a, only_b = int(np.sum((a == y) & (b != y))), int(np.sum((a != y) & (b == y)))
    conf = pa.max(1)
    binned = np.digitize(conf, BINS) - 1
    out = {'n': int(len(y)), 'fp32_acc': float(np.mean(a == y)), 'int8_acc': float(np.mean(b == y)),
           'fp32_bal_acc': bal_acc(y, a), 'int8_bal_acc': bal_acc(y, b),
           'flip_rate': float(np.mean(a != b)), 'only_fp32_right': only_a, 'only_int8_right': only_b,
           'mcnemar_p': float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0,
           'mean_conf_fp32': float(conf.mean()),
           'conf_bin_share': [float(np.mean(binned == k)) for k in range(len(BINS) - 1)],
           'conf_bin_flip': [float(np.mean((a != b)[binned == k])) if np.any(binned == k) else None
                             for k in range(len(BINS) - 1)],
           'per_class_recall_fp32': [float(np.mean(a[y == c] == c)) if np.any(y == c) else None for c in range(len(CLASSES))],
           'per_class_recall_int8': [float(np.mean(b[y == c] == c)) if np.any(y == c) else None for c in range(len(CLASSES))]}
    out.update(boot(y, a, b))
    return out

def expected_flip(home_res, res):
    # Flip rate this region would have if each confidence bin flipped as often as at home.
    tot, w = 0.0, 0.0
    for share, hf in zip(res['conf_bin_share'], home_res['conf_bin_flip']):
        if hf is not None and share > 0:
            tot += share * hf; w += share
    return tot / w if w else None

EPOCHS = 1 if SMOKE else 10
QAT_EPOCHS = 1 if SMOKE else 3
SEEDS = [int(x) for x in os.environ.get('SEEDS', '0').split(',')]   # e.g. SEEDS=1,2 for more seeds
RESULTS = {'summary': SUMMARY, 'epochs': EPOCHS, 'qat_epochs': QAT_EPOCHS, 'seeds': SEEDS, 'image_size': SIZE, 'input_clip_sd': CLIP, 'conf_bins': BINS[:-1] + [1.0], 'runs': []}
ytr = y[train]
for variant, bands in [('all13', BANDS['all13'])]:
    stats = band_stats(bands)
    Xtr = take(train, bands)
    tests = {}
    for k, msk in SETS.items():                          # test sets live on disk, memory-mapped, so QAT has room
        if msk.any():
            path = f'{WORK}/test_{k}_{variant}.npy'
            arr = take(msk, bands).numpy()
            np.save(path, arr); del arr; gc.collect()
            tests[k] = (OnDisk(np.load(path, mmap_mode='r')), y[msk])
    del X, Xt; gc.collect(); print('data ready', {k: len(v[1]) for k, v in tests.items()}, len(ytr), flush=True)
    for seed in SEEDS:
        t0 = time.time()
        m = train_model(Xtr, ytr, stats, seed, EPOCHS)
        cal = Xtr[torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(seed))[:24 * 64]]
        q = quantize(m, cal, stats)                      # post-training quantization (PTQ)
        t1 = time.time()
        qq = qat(m, Xtr, ytr, stats, seed, QAT_EPOCHS)   # quantization-aware training (QAT)
        run = {'variant': variant, 'seed': seed, 'train_seconds': round(t1 - t0, 1), 'qat_seconds': round(time.time() - t1, 1),
               'size_mb_fp32': round(size_mb(m), 2), 'size_mb_int8': round(size_mb(q), 2), 'tests': {}, 'tests_qat': {}}
        for name, (Xs, ys) in tests.items():
            pa, _ = predict(m, Xs, stats, device=DEV)             # FP32 on the GPU
            pb, _ = predict(q, Xs, stats); pc, _ = predict(qq, Xs, stats)   # INT8 on the CPU
            ms_a, ms_b, ms_c = cpu_ms(m, Xs, stats), cpu_ms(q, Xs, stats), cpu_ms(qq, Xs, stats)
            for key, pq, ms_q in [('tests', pb, ms_b), ('tests_qat', pc, ms_c)]:
                r = compare(ys, pa, pq)
                r.update(cpu_ms_fp32=round(ms_a, 3), cpu_ms_int8=round(ms_q, 3))
                run[key][name] = r
        for key in ['tests', 'tests_qat']:
            if 'home' in run[key]:
                for name, r in run[key].items():
                    r['expected_flip_from_home_confidence'] = expected_flip(run[key]['home'], r)
        RESULTS['runs'].append(run)
        fmt = lambda d: {k: (round(v['fp32_acc'], 4), round(v['int8_acc'], 4), round(v['flip_rate'], 4)) for k, v in d.items()}
        print(variant, seed, 'PTQ', fmt(run['tests']), f"{run['train_seconds']} s")
        print(variant, seed, 'QAT', fmt(run['tests_qat']), f"{run['qat_seconds']} s")
    del Xtr, tests                                       # free this variant's copies before the next one

for f in glob.glob(f'{WORK}/test_*.npy'):                 # free the disk space used by the memory-mapped test sets
    os.remove(f)
RESULTS['finished_utc'] = time.strftime('%Y-%m-%d %H:%M', time.gmtime())
RESULTS['torch'] = torch.__version__
RESULTS['device'] = torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'
OUT_NAME = 'qat_cpu_results.json' if SEEDS == [0] else f"qat_cpu_results_s{'-'.join(map(str, SEEDS))}.json"
with open(f'{WORK}/{OUT_NAME}', 'w') as f:
    json.dump(RESULTS, f, indent=1)
print('===RESULTS_JSON_START===')
print(json.dumps(RESULTS, separators=(',', ':')))
print('===RESULTS_JSON_END===')