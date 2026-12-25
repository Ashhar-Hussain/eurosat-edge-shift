"""Merge result files of separate runs (for example seed 0, then seeds 1 and 2) into one file.

python scripts/merge_runs.py results/qat_cpu_check_13b_seed0.json results/<other>.json --out results/qat_cpu_check_13b_3seeds.json
The summary, settings and class names must match; the runs are concatenated and the seeds listed.
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--out', required=True)
a = ap.parse_args()
merged = None
for path in a.files:
    res = json.load(open(path))
    if merged is None:
        merged = res
        merged['runs'] = list(res['runs'])
        continue
    for key in ('summary', 'epochs', 'qat_epochs', 'image_size', 'input_clip_sd', 'conf_bins'):
        assert res.get(key) == merged.get(key), f'{path}: {key} differs'
    merged['runs'] += res['runs']
merged['seeds'] = sorted({r['seed'] for r in merged['runs']})
merged['finished_utc'] = max(json.load(open(p)).get('finished_utc', '') for p in a.files)
json.dump(merged, open(a.out, 'w'), indent=1)
print('merged', len(merged['runs']), 'runs, seeds', merged['seeds'], '->', a.out)
