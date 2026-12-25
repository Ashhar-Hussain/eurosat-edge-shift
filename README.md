# Does 8-bit compression hurt new regions most? Sentinel-2 land cover across Europe (EuroSAT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/eurosat-edge-shift/blob/main/notebooks/eurosat_edge_shift.ipynb)

Land-cover classifiers for satellite images may have to run on small devices, on board a satellite or in the field, and the landscape changes from region to region. This study asks whether post-training 8-bit quantization, usually close to free on familiar data, costs more in regions the model never saw.

**Short answer from the first full run:** the region was not the main problem. Post-training INT8 cost about **12 accuracy points even on held-out patches from the training region**, for the 13-band model and the visible-band model alike. The loss sits in a few smooth, low-contrast classes. Herbaceous vegetation fell from 99% to 39% recall at home (13 bands), and pasture and sea or lake lost 40 to 50 points (visible bands). Other classes barely moved. A one-seed CPU check of **quantization-aware training** brings the loss down to 1 to 3 points in every region (see [Fixes tried](#fixes-tried)).

![INT8 accuracy loss by region and per-class recall](assets/int8_loss.png)

## Setup

- **Data:** [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019; MIT licence): 27,000 Sentinel-2 patches, 64 x 64 pixels at 10 m, 10 land-cover classes, all 13 spectral bands.
- **Split:** TorchGeo's spatial split by longitude. Training uses only Western Europe (21°W to 10.5°E; 13,771 patches). Tests use 2,429 held-out Western patches (home), 5,400 from Central Europe (10.5°E to 17.4°E) and 5,400 from Eastern Europe (17.4°E to 33.5°E).
- **Model:** MobileNetV2 (ImageNet weights, torchvision's quantizable version), fine-tuned for 10 epochs at 128 x 128. One model uses all 13 bands and one uses the three visible bands, with three seeds each. Inputs are standardised per band and clipped at ±4 standard deviations (see [Fixes tried](#fixes-tried)).
- **Compression:** post-training static INT8 (x86 backend, per-channel weights, histogram-calibrated activations), calibrated on 1,536 training patches.
- **Metrics:** accuracy and balanced accuracy, paired bootstrap intervals, flip rate (predictions that change after quantization), McNemar's test, recall per class, and a confidence-matched check of whether new regions flip more than their lower confidence explains.

## Results

Means over 3 seeds, with the seed range in brackets. NVIDIA L4 on Colab, PyTorch 2.14; raw numbers in [`results/ptq_run_clip4.json`](results/ptq_run_clip4.json).

| Bands | Region | Patches | FP32 accuracy | INT8 accuracy | Change (points) | Predictions changed | Expected from confidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All 13 bands | Home (West, held out) | 2,429 | 99.2% | 87.2% | -12.0 (-14.1 to -9.6) | 12.5% (10.3–14.7) | 12.5% |
| All 13 bands | Central Europe | 5,400 | 97.7% | 92.0% | -5.7 (-6.4 to -4.7) | 7.8% (6.9–8.5) | 14.0% |
| All 13 bands | Eastern Europe | 5,400 | 96.5% | 83.3% | -13.2 (-15.5 to -10.9) | 15.2% (12.9–17.7) | 14.2% |
| Visible bands | Home (West, held out) | 2,429 | 99.1% | 87.4% | -11.7 (-14.2 to -10.3) | 12.5% (11.2–15.0) | 12.5% |
| Visible bands | Central Europe | 5,400 | 97.2% | 82.8% | -14.4 (-17.1 to -10.6) | 16.5% (13.1–19.0) | 13.8% |
| Visible bands | Eastern Europe | 5,400 | 95.6% | 82.0% | -13.6 (-15.4 to -12.4) | 16.1% (15.1–18.0) | 15.2% |

"Expected from confidence" is the flip rate a region would have if each confidence bin flipped as often as it does at home. New regions are classified with lower confidence, so some extra flipping is expected there.

What the numbers say:

1. **INT8 failed at home, not only abroad.** Losing 10 to 14 points on held-out patches from the training region rules out geography as the main cause. Every difference in the table is significant (McNemar p < 1e-40 in every cell).
2. **The damage is concentrated in a few classes.** At home, recall of herbaceous vegetation fell from 99.3% to 38.6% and pasture from 98.7% to 62.8% with 13 bands. With visible bands, pasture fell to 51.3% and sea or lake to 57.5%. Forest, residential, industrial and highway stayed near 100%. In Eastern Europe, 13-band pasture recall fell from 63.5% to 9.3%. These classes are large, smooth, low-contrast surfaces, so the cues between them are small differences in brightness that 8-bit rounding can erase.
3. **New regions were not consistently worse.** With 13 bands, Central Europe lost less than home (5.7 against 12.0 points) and flipped fewer predictions than its confidence predicts (7.8% against 14.0%). Eastern Europe flipped about as much as expected. With visible bands, Central and Eastern Europe flipped 1 to 3 points more than expected. Region effects are small next to the class effect.
4. **INT8 is still 3.5 times smaller and about 8 times faster on CPU** (2.64 MB against 9.18 MB; 0.84 against 6.78 ms per patch). The speed and size are worth having only if the accuracy can be recovered.

## Fixes tried

- **Clipping the inputs.** In a first attempt, the inputs were standardised per band but not clipped, and the 13-band INT8 model flipped about a quarter of its predictions even at home. That run was stopped, and its outputs were not kept. The cause: a few extreme pixels stretch the single 8-bit input range, from bright surfaces and from the cirrus band B10, whose spread is tiny. In the training patches the largest standardised value reached 69 standard deviations, and 0.9% of B10 pixels lay beyond 4. A CPU check on a subset (64 x 64, 2 epochs; [`scripts/clip_check_cpu.py`](scripts/clip_check_cpu.py), [`results/clip_check_cpu.json`](results/clip_check_cpu.json)) cut home flips from 7.8% to 1.7% with clipping at ±4. All runs above use the clip. At full size and 10 epochs the clip was not enough on its own.
- **Quantization-aware training: a CPU check (one seed, 13 bands).** The notebook's QAT recipe (3 epochs of fine-tuning with fake-quantized weights and activations, then INT8; each batch of 128 run in two halves to fit in 8 GB of RAM) was run on a CPU with seed 0 ([`scripts/qat_cpu_check.py`](scripts/qat_cpu_check.py), [`results/qat_cpu_check_13b_seed0.json`](results/qat_cpu_check_13b_seed0.json)). Post-training INT8 in this run lost 13.5, 6.8 and 15.1 points, close to the three-seed GPU means above. QAT cut the losses to 1.5, 2.9 and 0.9 points:

| Region | Patches | FP32 | INT8 after training (PTQ) | INT8 trained for it (QAT) | Predictions changed, PTQ | Predictions changed, QAT | Expected from confidence, QAT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Home (West, held out) | 2,429 | 99.3% | 85.9% (-13.5) | 97.9% (-1.5) | 13.8% | 1.9% | 1.9% |
| Central Europe | 5,400 | 97.9% | 91.1% (-6.8) | 95.0% (-2.9) | 8.3% | 4.0% | 2.8% |
| Eastern Europe | 5,400 | 96.6% | 81.6% (-15.1) | 95.7% (-0.9) | 17.5% | 3.2% | 3.2% |

![PTQ against QAT: accuracy change by region, and recall per class at home](assets/ptq_vs_qat_cpu.png)

  What the check shows:
  1. **The class collapse came from the quantization recipe, not from the data.** With QAT, herbaceous vegetation recovers from 32% to 97% recall at home and pasture from 64% to 99%. One class moves the other way: permanent crop falls from 99% to 90%.
  2. **With the class problem gone, a regional effect shows.** Central Europe changes 4.0% of its predictions, more than the 2.8% its confidence would predict; Eastern Europe changes 3.2%, as its confidence predicts. One seed cannot settle this; the notebook's full run (three seeds, both band sets) will.
  3. **QAT keeps the gains.** INT8 is still 3.5 times smaller (2.64 against 9.18 MB) and about 3 times faster on this CPU (1.2 against 3.7 ms per patch at home).

- **Still to run:** the notebook's full QAT run (three seeds, 13 and visible bands) and the diagnostic ([`scripts/diagnose_int8.py`](scripts/diagnose_int8.py)) that splits the post-training loss into input rounding, the first layer, calibration size and observer choice.

## Limitations

- One architecture (MobileNetV2). Post-training INT8 has three seeds per band set; quantization-aware training has one seed (13 bands) so far. A different backbone or per-channel activation scaling may behave differently.
- EuroSAT patches are small and centred on one class each, so the setting is simpler than mapping whole scenes.
- The spatial split follows longitude only; climate and land-use change along other directions too.

## Run it

Open the [notebook](notebooks/eurosat_edge_shift.ipynb) with the Colab badge, choose a GPU runtime and run all cells. It downloads EuroSAT and the split files from TorchGeo's copy on the Hugging Face Hub. Then:

```bash
python scripts/summarize.py results/<results file>.json     # the table above
python scripts/plot_results.py results/<results file>.json   # the figure
```

## Data and licence

EuroSAT: Helber, Bischke, Dengel and Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE JSTARS 2019 (MIT licence). Code in this repository: MIT licence.
