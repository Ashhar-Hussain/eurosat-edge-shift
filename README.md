# Does 8-bit compression hurt new regions most? Sentinel-2 land cover across Europe (EuroSAT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/eurosat-edge-shift/blob/main/notebooks/eurosat_edge_shift.ipynb)

Land-cover classifiers for satellite images may have to run on small devices, on board a satellite or in the field, and the landscape changes from region to region. This study asks whether post-training 8-bit quantization, usually close to free on familiar data, costs more in regions the model never saw.

## Setup

- **Data:** [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019; MIT licence): 27,000 Sentinel-2 patches, 64 x 64 pixels at 10 m, 10 land-cover classes, all 13 spectral bands.
- **Split:** TorchGeo's spatial split by longitude. Training uses only Western Europe (about 9°W to 10°E); tests use held-out Western patches (home), Central Europe (about 11°E to 17°E) and Eastern Europe (about 18°E to 33°E).
- **Model:** MobileNetV2 (ImageNet weights, torchvision's quantizable version) fine-tuned at 128 x 128 on all 13 bands, and on the three visible bands for comparison; three seeds each.
- **Compression:** post-training static INT8 (x86 backend), calibrated on training patches only.
- **Metrics:** accuracy and balanced accuracy, paired bootstrap intervals, flip rate (predictions that change after quantization), McNemar's test, recall per class, and a confidence-matched check of whether new regions flip more than their lower confidence explains.

## Results

Running.

## Run it

Open the [notebook](notebooks/eurosat_edge_shift.ipynb) with the Colab badge, choose a GPU runtime and run all cells. It downloads EuroSAT and the split files from TorchGeo's copy on the Hugging Face Hub.

## Data and licence

EuroSAT: Helber, Bischke, Dengel and Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE JSTARS 2019 (MIT licence). Code in this repository: MIT licence.
