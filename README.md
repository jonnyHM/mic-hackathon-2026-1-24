# DEFT (Drift-corrected Electronic Fingerprinting of defecTs): defects in MoS₂ from conductive atomic force microscopy bias sweeps (Machine Learning for Microscopy Hackathon 3, problem 1.24)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jonnyHM/mic-hackathon-2026-1-24/blob/main/notebooks/quickstart_colab.ipynb) Quick start: `notebooks/quickstart_colab.ipynb` downloads the data from the organisers' Box folder and reproduces every number below in a few minutes on a central processing unit (CPU). To run it on your own computer instead: [three commands](#run-it-on-your-own-computer), about 3 minutes.

Team: Jonathan Hadji-Minaglou, Benjamin Rotonnelli, Mohamed Lahouij, Heba Elmaghrabi.

**Result.** With no prior knowledge of positions or voltages, the pipeline corrects drift, finds the defects, and gives each one a current-voltage (I-V) curve and a differential conductance (dI/dV) curve with 95 % bands. Every defect it finds (two in the 86 nm field, one in the 10 nm field) shows the same pattern: it conducts less than the surrounding molybdenum disulfide (MoS₂) on both sides of 0 V. At +1 to +2 V it carries only 41-84 % of the background current. Between about -0.7 and -0.2 V it looks bright in the current maps, but the current there is negative, so bright means the defect current stays 1-11 pA closer to its 0 V value than the background current does: less current, not more. The defect's low-current window therefore reaches further on both sides than the background's (on the negative side down to about -0.5 to -0.7 V instead of -0.4 V; on the positive side its current rises later and stays lower). We read this as a locally wider gap with lower conduction, not as a state inside the gap, which would add current. The two sweep directions place the window edges up to 0.2 V apart (hysteresis). Two further small spots pass every check but conduct like the background (within 10 %); we list them as weak features, not defects.

![maps](figures/maps.png)

## What it does (challenge items 1-6)
1. **Drift.** Each scan has a trace and a retrace image. Their shift is measured by cross-correlation, and the two are averaged. Scan-to-scan shifts come from all pairs of informative scans. We take the largest |correlation|, so a contrast that flips sign with bias still registers. A robust least-squares fit turns the pair shifts into one offset per scan. A Gaussian process (GP) in time fills the scans with no usable contrast, and its spread is kept as uncertainty.
2. **Detect and track.** All aligned images form one (x, y, bias) cube per field. Detector 1 marks pixels whose current departs from the background at many biases, after removing gradients broader than 8 nm (86 nm field). Detector 2 segments the single highest-contrast unsaturated image with OpenCV. Because drift is corrected, every region is followed through all 41 biases, including those where it is invisible. **Held-out check:** a region found in one sweep must also stand out in the other sweep (its mask moved to 2000 random places gives the chance level, Bonferroni-corrected), and its I-V must differ from the background by more than 3 standard errors at 3 or more biases in each sweep.
3. **I-V and dI/dV.** For each region and for the background, we average 4 images per bias (2 scans x trace/retrace). The error bars combine the repeat spread with the registration uncertainty, by moving the mask by random offsets. A GP smooths each curve, and dI/dV with its band comes from GP posterior samples. **Calibrated bands:** fitted on scan A, the nominal 95 % band covered only 87 % of the held-out scan B points (574 points). The bands are therefore widened 1.77x (split conformal), which gives 94 % on held-out points.
4. **Classify.** Topography first: drift-aligned Height shows no step at any region (core minus surrounding ring at most 2.3 pm, within 2 standard errors; `scripts/topography.py`), a resolved topographic step is absent, which supports an electronic origin of the contrast. The Z sensor channel shows 1.4 pm at defect 3 (3 standard errors), which we read as noise. Then the I-V: each region gets a per-bias fingerprint: bright, dark or same as background, from a percentile test against the background. Each pixel is placed in a two-dimensional (2D) map (contrast at +1 to +2 V vs contrast at negative bias inside and just below the background gap), and a Gaussian mixture flags pixels it cannot assign: 1 % of the 86 nm field, mostly defect rims. **Trained classifier** (`scripts/train_classifier.py`): three real defects are too few to train on, so a logistic regression learns four simulated defect types (wider gap + low conduction, low conduction only, high conduction, wider gap only) plus "no defect" from 60 simulated series that went through this same pipeline. On 18 held-out series it is right for 93 % of 86 regions (gradient boosting 95 %; chance 23 %). It answers "unknown" when unsure (below 0.6 probability) or when a region lies outside the training data.
5. **Gap ranges.** Two different ranges are reported. The *background gap* is where the background current stays within 25 pA of its 0 V value: -0.4 to +0.3 V (86 nm) and -0.4 to +0.7 V (10 nm). The *defect bright run* (-0.7 to -0.2 V) is where the defect current differs from the background current by a percentile test; it overlaps the negative half of the background gap and continues below its lower edge, where the background current has already turned on but the defect current has not. Bright there means less current (see Result).
6. **General.** The only material-specific inputs are the pixel size (smoothing is set in nm) and the bias list. No defect position, shape or voltage is given.

| defect (field) | centre (nm) | current ratio at +1 to +2 V, down / up | bright run (less negative current), down sweep | same, up sweep | turns dark (less positive current) from |
|---|---|---|---|---|---|
| 2 (86 nm) | 57.7, 30.2 | 0.49 / 0.41 | -0.5 to -0.1 V | -0.7 to -0.2 V | +0.1 V down, +0.3 V up |
| 3 (86 nm) | 25.9, 57.5 | 0.65 / 0.50 | -0.4 to -0.2 V | -0.7 to -0.3 V | +0.1 V down, +0.3 V up |
| 1, 4 (86 nm, weak features) | 10.0, 17.0; 66.7, 78.1 | 0.97 / 0.94; 0.95 / 1.04 | none | none | region 1: none; region 4: +0.2 to +0.5 V, down sweep only |
| 1 (10 nm) | 4.2, 6.4 | 0.63 / 0.84 | -0.6 to 0.0 V | -0.7 to -0.2 V | patchy: +0.7 V down, +0.5 V up |

![iv](figures/iv.png)

**Interactive demo** (`demo/index.html`): hover any pixel to see its I-V and dI/dV with the region's GP band, the background and the other sweep, plus the classifier result. Two buttons export the hovered curve or all regions as CSV (GP curve with 95 % band and the measured means with standard errors). The 2D feature map marks the hard pixels; a drift chart and the adaptive-sampling result are included. The data are not in the repository (licence), so build them first: `python -m scripts.make_demo_data --area 86nm` and `--area 10nm` after `run_area`, then `python -m http.server -d demo` and open http://localhost:8000. The same curves are in `results/<area>/iv_gp.csv` and `iv_points.csv`.

**Classifier on the real regions** (`results/classifier/real_predictions.csv`):

| region | detected as | classifier | probability |
|---|---|---|---|
| 86 nm, 2 | defect | wider gap + low conduction | 0.99 |
| 86 nm, 3 | defect | unknown (outside training data; top class wider gap + low conduction) | 0.92 |
| 10 nm, 1 | defect | wider gap + low conduction | 0.73 |
| 86 nm, 1 | weak feature | wider gap only | 0.66 |
| 86 nm, 4 | weak feature | no defect | 0.92 |

## Benchmark (synthetic, known truth)
On 24 synthetic series built from the real noise, drift and background I-V (`scripts/benchmark.py`, docs/DETAILS.md 8): 92 % of 65 planted defects found (recall); 83 % of reported regions are planted defects (precision; 0.42 extra regions per series, none labelled "defect"), drift error 0.8 nm (root mean square), defect-minus-background current within 4.7 pA at |V| ≤ 1 V (the data owners' analysis: 95 pA). Plain (signed) correlation finds 76 % and measures drift in almost no scans. Weak point: if every defect is small or weak, drift is not measured.

![benchmark](figures/benchmark.png)

**Adaptive voltage sampling** (`scripts/adaptive_sampling.py`, DETAILS 12; simulation only): measuring 20 of the 41 voltages chosen where the GP is least certain (after 5 evenly spaced ones) gives a 28 % lower median reconstruction error than 20 evenly spaced voltages, better on 133 of 136 synthetic defect curves. At 21 voltages (exactly every second one) the gain is 19 %, at 8-16 voltages 9-19 %. The choice puts more voltages on the conduction onset (+0.3 to +1.8 V). It is a planning tool for future measurements and has not been run on the instrument. The demo page shows it.

![adaptive](figures/adaptive_bias.png)

**Time vs voltage drift** (DETAILS 9): a y shift of about 0.3 nm follows each 0.1 V step but does not build up over a sweep; any lasting voltage-linked shift is below about 2 nm/V.

## Originality and scientific contribution
The data owners published the measurement and a manual analysis (Evans, Garibay, Kuhls, Baykara, *ACS Omega* 11, 66942 (2026), [doi:10.1021/acsomega.6c07020](https://doi.org/10.1021/acsomega.6c07020), arXiv:2604.23391): a Gaussian fit to each visible defect in each image and a 5th-order polynomial to the I-V, with no registration and no error bars. What we developed beyond it:
- **Automated drift correction** across all 164 scans of a field, robust to the contrast flipping sign with bias (|correlation|, all scan pairs, GP in time for scans without contrast).
- **Position-free defect detection** on the (x, y, bias) cube, with a held-out sweep check and an I-V check; no defect position, shape or voltage is given.
- **Tracking at all 41 voltages, including where the contrast disappears**: their fit measures a region at 7 of 41 voltages on average, our drift-corrected masks at 41 of 41.
- **Uncertainty-aware spectroscopy**: I-V and dI/dV with calibrated 95 % bands (94 % held-out coverage), for both sweep directions.
- **Validation with known truth**: synthetic benchmark (recall 92 %, precision 83 %) and a trained classifier with an "unknown" answer.
- **Adaptive voltage sampling** (simulation): 28 % lower error at 20 of 41 voltages.

The detailed comparison:
The data owners published the measurement and a manual analysis: Evans, Garibay, Kuhls, Baykara, *ACS Omega* 11, 66942 (2026), [doi:10.1021/acsomega.6c07020](https://doi.org/10.1021/acsomega.6c07020), arXiv:2604.23391. They fit a Gaussian to each visible defect in each image and a 5th-order polynomial to the I-V. Run on our registered data (`scripts/baseline_evans.py`), that fit measures a region's current at 7 of 41 biases on average per region and sweep (0 to 17); our tracking in a drift-corrected frame measures it at all 41. Predicting the held-out repeat scan at |V| ≤ 1 V, the polynomial misses by 63 pA (median) and our GP by 6 pA. Over the full ±2 V range the two are equal (156 vs 154 pA), and the GP is as accurate as the raw repeat scan; its gain is the bands and the range near 0 V. What we add is the combination: every bias registered to one drift-corrected frame, defects found and followed without known positions, held-out checks, and calibrated I-V and dI/dV bands for both sweep directions.

## Limits
- Drift, 86 nm field: 6.0 nm (y) and 5.0 nm (x) over 52 min. 99 of 164 scans are measured, with a median scatter of 0.18 px. For the rest the GP gives up to 2.8 px (0.9 nm) standard deviation.
- 10 nm field: the atomic lattice and line streaks leave only broad features to register on. The offsets scatter by up to 0.65 nm, which is small next to the defect (about 3-4 nm across, cut by the field edge) but too large to follow single atoms. A lattice-chain registration on Deflection sharpened the lattice but did not agree better between sweeps at all biases, so it is not used.
- The 0 V current is -20 pA, an amplifier offset that we do not subtract. The flat -50 pA plateau from -2 to -0.5 V may also be an offset.
- An earlier version reported a third 86 nm "defect" at (75.7, 59.1) nm. It was a patch of a broad left-to-right current gradient (anomaly z 5.1 vs 34-36 for the defects). Gradient removal and the held-out check drop it.
- Statistical validation differs between the fields. 86 nm: each region found in one sweep is confirmed on the other sweep by a permutation test, then by the I-V check. 10 nm: the defect covers about a third of the field, so the permutation test cannot be applied; the defect is kept by the I-V check alone (more than 3 standard errors at 3 or more voltages in each sweep).
- The classifier knows only the simulated types. Real region 3 (86 nm) is the most likely "wider gap + low conduction" (probability 0.92) but is flagged outside the training data: in the up sweep its current stays close to the 0 V value over the whole -0.8 to 0 V window, wider than any simulated type. Its ring at -2 V is not simulated.

## Run it on your own computer
Tested from a clean clone on Linux (Python 3.13, 4 CPU cores, 15 GB memory, no graphics processing unit (GPU)) on 17 Dec 2026. No GPU is needed. Disk: about 0.6 GB for the Python packages and 0.75 GB for the data. On Windows the steps are the same; use the PowerShell lines.

**1. Set up** (about 1 min)
```bash
git clone https://github.com/jonnyHM/mic-hackathon-2026-1-24.git
cd mic-hackathon-2026-1-24
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Python 3.12 or 3.13 (the versions in `requirements.txt` were tested with 3.13).

**2. Get the data** (about 1.5 min)
```bash
python -m scripts.get_data                  # 328 .ibw files, about 740 MB, into data/raw/Dataset1..Dataset4
python -m scripts.get_data --datasets 1,2   # only the 86 nm field (Datasets 1 and 2), about half the size
```
The files come from the organisers' Box folder. They belong to the challenge owners (University of California, Merced) and are not in this repository.

**3. Quick start** (about 40 s)
```bash
python -m scripts.run_area --area 86nm
```
It prints a summary and a table of four regions: regions 2 and 3 are `defect`, regions 1 and 4 are `weak feature`. Results go to `results/86nm/` (`regions.csv` per region, `iv_gp.csv` I-V and dI/dV with bands, `drift.csv`, `summary.json`).

**All commands**
```bash
python -m scripts.run_area --area 10nm      # the 10 nm field (Datasets 3 and 4)
python -m scripts.run_area --data path/to/data --area 86nm --out my_results   # other data folder or output folder
python -m scripts.calibrate_bands           # held-out band calibration; rerun run_area afterwards
python -m scripts.baseline_evans            # the data owners' analysis on the same data
python -m scripts.benchmark                 # synthetic benchmark with known truth (24 series)
python -m scripts.make_figures              # figures/
```

Details, every number and design choices: `docs/DETAILS.md`.

Use of artificial intelligence: Claude (Anthropic) assisted with coding and refined the texts.
