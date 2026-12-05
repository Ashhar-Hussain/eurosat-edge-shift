# Diagnose the 13-band INT8 accuracy loss. Run inside the notebook after the main cells
# (it reuses the notebook's data, prep(), train_model() and compare()):
#   exec(urllib.request.urlopen(RAW_URL).read().decode())
# It trains one 13-band model and quantizes it several ways, to find which part of the
# INT8 pipeline loses the accuracy.
import copy, time, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.ao.quantization import QConfig, QuantStub, DeQuantStub, MinMaxObserver, HistogramObserver, FakeQuantize, default_per_channel_weight_observer

DIAG = {'clip_sd': CLIP, 'image_size': SIZE, 'epochs': EPOCHS, 'variants': {}}
bands = BANDS['all13']; stats13 = band_stats(bands)
pick = take if 'take' in globals() else (lambda mask, b: Xt[mask][:, b])   # newer notebooks hold one copy
Xtr13 = pick(train, bands)
tests13 = {k: (pick(mk, bands), y[mk]) for k, mk in SETS.items() if mk.any()}
on_gpu = {'device': DEV} if 'cpu_ms' in globals() else {}                    # float models may run on the GPU
t0 = time.time()
m13 = train_model(Xtr13, y[train], stats13, 0, EPOCHS)
print('trained in', round(time.time() - t0), 's')
cal13 = Xtr13[torch.randperm(len(Xtr13), generator=torch.Generator().manual_seed(0))[:24 * 64]]
fp = {k: predict(m13, Xs, stats13, **on_gpu)[0] for k, (Xs, ys) in tests13.items()}

def calibrate_convert(q, n_batches=24):
    torch.ao.quantization.prepare(q, inplace=True)
    with torch.no_grad():
        for k in range(n_batches):
            xb = cal13[(k * 64) % len(cal13):(k * 64) % len(cal13) + 64]
            q(prep(xb, stats13, False))
    torch.ao.quantization.convert(q, inplace=True)
    return q

def full_int8(qconfig, n_batches=24):
    q = copy.deepcopy(m13).eval(); q.fuse_model(is_qat=False)
    torch.backends.quantized.engine = 'x86'
    q.qconfig = qconfig
    return calibrate_convert(q, n_batches)

class FloatFirst(nn.Module):
    # first conv block in float, the rest INT8 (a common deployment choice)
    def __init__(self, fused):
        super().__init__()
        self.first = fused.features[0]
        self.quant = QuantStub(); self.rest = nn.Sequential(*list(fused.features)[1:]); self.classifier = fused.classifier; self.dequant = DeQuantStub()
    def forward(self, x):
        x = self.quant(self.first(x))
        x = F.adaptive_avg_pool2d(self.rest(x), 1)
        return self.dequant(self.classifier(torch.flatten(x, 1)))

def float_first(qconfig):
    fused = copy.deepcopy(m13).eval(); fused.fuse_model(is_qat=False)
    w = FloatFirst(fused).eval(); torch.backends.quantized.engine = 'x86'
    w.qconfig = qconfig; w.first.qconfig = None
    return calibrate_convert(w)

class InputOnly(nn.Module):
    # float model, only the input rounded to 8 bits the way the INT8 model's QuantStub does
    def __init__(self, model, scale, zp, qmin, qmax):
        super().__init__(); self.m = model; self.s = scale; self.z = zp; self.lo = qmin; self.hi = qmax
    def forward(self, x):
        q = torch.clamp(torch.round(x / self.s) + self.z, self.lo, self.hi)
        return self.m((q - self.z) * self.s)

def evaluate(name, model, opts={}):
    t = time.time(); row = {}
    for k, (Xs, ys) in tests13.items():
        pb = predict(model, Xs, stats13, **opts)[0]
        r = compare(ys, fp[k], pb)
        row[k] = {'fp32_acc': round(r['fp32_acc'], 4), 'int8_acc': round(r['int8_acc'], 4), 'flip_rate': round(r['flip_rate'], 4)}
    DIAG['variants'][name] = row
    print(f'{name:38s}', {k: (v['int8_acc'], v['flip_rate']) for k, v in row.items()}, f'{time.time() - t:.0f} s')

default_q = torch.ao.quantization.get_default_qconfig('x86')
q0 = full_int8(default_q); evaluate('default x86 (as in the study)', q0)
in_scale, in_zp = q0.quant.scale.item(), q0.quant.zero_point.item()
DIAG['input_scale'] = in_scale; DIAG['input_zero_point'] = in_zp
print('input quantization range:', round((0 - in_zp) * in_scale, 2), 'to', round((127 - in_zp) * in_scale, 2))
evaluate('float model, only the input in 8 bits', InputOnly(m13, in_scale, in_zp, 0, 127).eval(), on_gpu)
evaluate('first conv in float, rest INT8', float_first(default_q))
evaluate('min-max activation ranges', full_int8(QConfig(activation=MinMaxObserver.with_args(reduce_range=True), weight=default_per_channel_weight_observer)))
evaluate('default, 4x more calibration', full_int8(default_q, n_batches=96))
print('===DIAG_JSON_START===')
print(json.dumps(DIAG, separators=(',', ':')))
print('===DIAG_JSON_END===')
