# Matching cartridge cases to the gun that fired them

Verification from 3D surface scans: given the breech-face impressions on two fired cartridge
cases, decide whether the **same gun** fired both. Two methods are compared on guns that were
never seen in training:

1. a classical **rotation-correlation baseline**, with no learned parameters, and
2. a **Siamese ResNet-18** trained with a contrastive loss.

> **Research exercise, not casework evidence.** The data cover 11 pistol slides of one model,
> one ammunition type and one instrument. Nothing here validates a method for forensic use.

## Result in one paragraph

On guns held out of training, the baseline separates same-gun from different-gun pairs
essentially perfectly (AUC 1.000 on every fold, pooled EER 0.003). A pretrained Siamese
ResNet-18 trained on 9 guns fits its training guns (train AUC 0.82 to 0.90) but is close to
chance on unseen ones (mean test AUC 0.557 over folds 1 to 4). An outline-only control network
scores the same, so there is no evidence the network learned tool marks that transfer. The
negative result for the network is reported as found.

## Results

Leave-guns-out cross-validation: 5 folds over guns 1 to 10, 2 held-out guns per fold, gun 11
always in training. Fold 0 was used to choose the Siamese settings, so it is the development
fold and the clean figure is the mean over folds 1 to 4.

| Method | Mean AUC, folds 1-4 | 95% CI over folds | TPR at 1% FPR | EER |
|---|---|---|---|---|
| Rotation-correlation baseline (masked) | **1.000** | not meaningful (see notes) | **1.000** | **0.003** |
| Siamese ResNet-18 (pretrained) | 0.557 | 0.504 to 0.610 | 0.028 | 0.456 |
| Outline-only control network | 0.561 | 0.351 to 0.770 | n/a | n/a |

Per fold (each fold: 72 same-gun and 81 different-gun test pairs, all from 2 unseen guns):

| Fold | Test guns | Baseline | Siamese | Outline only |
|---|---|---|---|---|
| 0 (dev) | 5, 7 | 1.000 | 0.639 | 0.615 |
| 1 | 3, 8 | 1.000 | 0.575 | 0.691 |
| 2 | 4, 6 | 1.000 | 0.578 | 0.647 |
| 3 | 1, 10 | 1.000 | 0.507 | 0.497 |
| 4 | 2, 9 | 1.000 | 0.567 | 0.407 |

Notes on reading the numbers:

- TPR at 1% FPR and EER are pooled over all 765 held-out pairs (360 same-gun, 405 different-gun).
  Each fold's Siamese network has its own score scale, so its scores are z-scored within the
  fold before pooling. The pooled Siamese operating points are therefore approximate.
- Over all five folds the Siamese mean is 0.573 (95% CI 0.515 to 0.631).
- The baseline AUC is 1.000 on every fold, so an interval over folds collapses to a point. Its
  pooled EER of 0.003 is roughly one error in 765 pairs, so 1.000 is rounded and is not a claim
  of perfection.
- Intervals are t-intervals over 4 folds of 2 guns each. Treat them as a guide, not as precise
  inference.

![AUC per fold](docs/per_fold_auc.png)

![Score distributions and pooled ROC](docs/report.png)

## What the baseline does

Scans of the same gun share tool marks, so one scan can be rotated and shifted until its marks
line up with the other's, and the best correlation is the score. Below, scan A is red and
scan B is cyan after alignment. Grey means the two agree.

![Cleaning pipeline](docs/pipeline.png)

| Same gun (score 0.71) | Different guns (score 0.14) |
|---|---|
| ![](docs/sweep_same.gif) | ![](docs/sweep_diff.gif) |

![Aligned same-gun pair](docs/match_same.png)

![Aligned different-gun pair](docs/match_diff.png)

These example pairs were fixed before looking at any results, not picked for appearance.

### A harder case

TW02-02 and TW02-03 come from the same gun but have only about 10-11% valid area each. The
baseline's strict overlap rule (at least 40% of the smaller scan) rejected the correct
alignment. Loosening it to 25% found it (score 0.71 at -24 degrees). A different-gun pair of
similarly sparse scans scores higher by chance (0.24), so the gap between the classes narrows
when two scans share little data.

| Same gun | Different guns |
|---|---|
| ![](docs/hard/match_same.png) | ![](docs/hard/match_diff.png) |

## Data

- **Scans:** the Weller (2012) P95 study from the NIST Ballistics Toolmark Research Database
  (doi:10.18434/M32021). Cartridge cases fired from 11 Ruger P95 pistol slides. Ten slides are
  consecutively manufactured, so every different-gun pair among them is a hard negative. Slide
  11 was added afterwards and is not part of the consecutive set.
- **Masks and redistribution:** Zemmels, Hofmann and Vanderplas, *Zemmels et al. (2023)
  Cartridge Case Scans*, figshare, doi:10.25380/iastate.19686297 (CC-BY 4.0). It provides the
  X3P scans with hand-drawn breech-face masks, which this project uses.
- **Size:** 95 scans, 11 guns, 9 scans per gun (5 for gun 11). One NanoFocus uSurf confocal
  microscope, 10x, 3.125 um per pixel, about 1200 x 1250 pixels per scan.
- **Naming:** `TW05-03` is gun 5, shot 3.

NIST's own bulk download returned server errors, so the figshare copy was used. The Fadul (2011)
scans in the same archive were not used.

## Method

1. **Read** the X3P files (heights to micrometres, invalid points to NaN) and the annotation
   mask. A unit test builds a small synthetic X3P and checks the reader recovers it exactly.
2. **Clean:** keep the largest connected valid region and shrink it 60 um away from the rim,
   remove the tilt plane (fitted inside the mask), reject spikes (6 robust sigma), band-pass
   25 to 250 um with masked (normalised) convolution, crop a fixed physical window centred on
   the ring, block-average to 256 x 256 (15.6 um per pixel), and normalise. Usable area is
   10 to 25% of each crop because the masks are partial crescents.
3. **Baseline:** normalised cross-correlation over rotation (4 degree steps, then 1 degree) and
   shifts of up to 16 pixels, computed only on pixels valid in both scans, with a minimum-overlap
   rule (`min_frac`, 0.25 for the reported results).
4. **Siamese network:** ImageNet-pretrained ResNet-18 with one input channel, a 64-dimensional
   L2-normalised embedding, contrastive loss (margin 1), AdamW (learning rate 3e-4, weight decay
   1e-2), 20 epochs of 256 pairs, batch size 32. Augmentation: rotation up to 30 degrees,
   Gaussian noise and random disc erasing. The last epoch is reported, with no checkpoint
   picking. At test time a pair is scored by the smallest embedding distance over rotations of
   -24 to +24 degrees.
5. **Evaluation:** leave-guns-out cross-validation. Pairs are formed only within a split, and
   tests assert that no gun appears on both sides.
6. **Controls:** a network that sees only the binary outline of the valid region, and a direct
   correlation of the outlines. Both test whether the outline alone carries identity.

## Findings

- **The baseline works on consecutively manufactured slides.** Same-gun pairs score a median of
  about 0.74. The highest different-gun score was 0.20 to 0.31, depending on the overlap rule.
  Same-gun rotation offsets are small (median -1 degree, interquartile range -6 to 5), with
  outliers such as -24 degrees.
- **Baseline errors come from low overlap.** Under the strict 40% rule, 2 of 370 same-gun pairs
  fell below the best different-gun score, both involving scans with only 10 to 13% valid area.
  One was recovered by loosening the rule. The sweep below shows the trade-off.
- **The Siamese network overfits and does not transfer.** Training AUC reaches 0.82 to 0.90
  while test AUC on unseen guns stays at 0.51 to 0.58. On fold 3, test AUC fell from 0.60 to
  0.51 while training AUC rose to 0.90.
- **Pretraining was necessary to learn at all.** On fold 0 a randomly initialised network stayed
  at training AUC about 0.55 after 20 epochs, against 0.82 with ImageNet weights. Freezing the
  first layers changed nothing measurable (test AUC 0.63 against 0.64).
- **The outline carries some identity signal.** Correlating the binary outlines alone gives AUC
  0.705 on a sample of 1,170 pairs, so same-gun scans tend to have similar outlines. The
  texture baseline still separates the classes inside every outline-similarity band (AUC 0.97
  to 1.00). The outline-only network matched the texture network on unseen guns (0.561 against
  0.557), so there is no evidence the texture network learned transferable tool marks. That
  control barely trained (training AUC 0.57 to 0.68), so this does not rule out outline leakage
  in a better-trained model.
- **Why the network fails is a hypothesis, not a result:** 9 training guns, partial crescent
  scans, and an embedding that must compress each scan without seeing the other. The network's
  one advantage is speed: one forward pass per scan, against about 2 s per pair for the
  baseline on a laptop CPU.

Baseline sensitivity to the minimum-overlap rule (1,170 pairs: 370 same-gun, 800 sampled
different-gun):

| `min_frac` | AUC | TPR at 1% FPR | Best different-gun score |
|---|---|---|---|
| 0.40 | 0.995 | 0.995 | 0.201 |
| **0.25 (used)** | 1.000 | 1.000 | 0.255 |
| 0.10 | 0.999 | 0.995 | 0.306 |

The value 0.25 was chosen from this three-point sweep on pairs that overlap the evaluation
pairs, so it is mildly tuned on evaluation data. The baseline has no trained parameters.

## Limitations

- Only 11 guns from one pistol model, one ammunition type and one instrument. Results need not
  carry over to other models, ammunition or instruments.
- Each test fold has only 2 guns, so fold-level AUCs are noisy. The outline control alone ranged
  from 0.41 to 0.69 across folds.
- Siamese settings were chosen on fold 0 from a few short runs (random initialisation,
  pretrained, pretrained with frozen layers). They were compared on a single fold and cannot be
  ranked reliably.
- Scans cover only 10 to 25% of the cropped area. The 60 um erosion step probably contributes:
  it turns every isolated dropout pixel into a diamond-shaped hole about 120 um across (visible
  in the right panel of the pipeline figure). This is an untested hypothesis. Filling small
  holes before eroding is a likely improvement left for future work, and every result would need
  re-running.
- The outline shortcut is probed but not eliminated.
- The baseline's near-perfect scores rest on 405 different-gun pairs in the fold evaluation and
  800 sampled ones in the `min_frac` sweep, out of 4,095 possible. Rare chance alignments that
  score high would show up with more pairs.
- Not validated for forensic use. The validity of firearm and toolmark identification is itself
  debated, and error rates measured here say nothing about casework.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11. Everything runs on CPU. The five
Siamese folds take about 1.5 hours, and the baseline on the held-out pairs about 25 minutes.

```bash
uv sync
uv run pytest -v                 # 15 tests

# Data: download "Zemmels et al. (2023) Cartridge Case Scans" from figshare
# and extract it to data/raw/zemmels/  (wellerMasked/, wellerProcessed/, fadulMasked/, ...)

uv run gunmatch manifest         # data/weller/manifest.csv and sanity checks
uv run gunmatch sheet            # raw contact sheet with mask outlines
uv run gunmatch clean            # cleaned scans -> data/weller/clean/
uv run gunmatch cleansheet       # cleaned scans, one row per gun

# Baseline on a sample of pairs, with the outline control and the overlap sweep
uv run gunmatch baseline-real --workers 4 --mask-control
uv run gunmatch baseline-real --workers 4 --min-frac 0.25 --out outputs/baseline_mf25.csv
uv run gunmatch baseline-real --workers 4 --min-frac 0.10 --out outputs/baseline_mf10.csv

# Siamese, one fold at a time (fold 0 is the development fold)
uv run python -m gunmatch.train_real --only-fold 0 --epochs 20 --pairs 256 --pretrained --tag _pre
```

The loops below are PowerShell. In bash, use `for f in 1 2 3 4; do ...; done`.

```powershell
# folds 1 to 4
1..4 | ForEach-Object { uv run python -m gunmatch.train_real --only-fold $_ --epochs 20 --pairs 256 --pretrained --tag "_final_f$_" }

# outline-only control, all folds
0..4 | ForEach-Object { uv run python -m gunmatch.train_real --mode mask --scale 0.25 --only-fold $_ --epochs 20 --pairs 256 --pretrained --tag "_ctl_f$_" }
```

```bash
# final comparison on identical held-out pairs, then figures
uv run python -m gunmatch.report
uv run python -m gunmatch.figures
uv run python -m gunmatch.figures --same TW02-02 TW02-03 --diff TW02-02 TW07-03 --out docs/hard --no-gifs
```

Outputs go to `outputs/` and figures to `docs/`. A synthetic-data path (`gunmatch synth`,
`gunmatch baseline`, `gunmatch train`) exercises the pipeline before any real data are used.

## Project layout

```
src/gunmatch/
  x3p.py          X3P reader (units, mask)
  manifest.py     scan-to-gun table and sanity checks
  clean.py        tilt removal, masked band-pass, crop, normalise
  baseline.py     masked rotation-correlation baseline
  dataset.py      balanced pair sampler with augmentation
  model.py        Siamese ResNet-18 and contrastive loss
  splits.py       grouped-by-gun splits
  train_real.py   leave-guns-out training on the real scans
  evaluate.py     pair scoring helpers
  report.py       baseline against network on identical held-out pairs
  figures.py      README figures and GIFs
  viz.py          contact sheets
  synthetic.py    synthetic guns for pipeline checks
  train.py        training loop for the synthetic data
tests/            15 tests: reader, cleaning, baseline, splits, folds, model
```

## Citations

- Zemmels, J., Hofmann, H., Vanderplas, S. *Zemmels et al. (2023) Cartridge Case Scans.*
  figshare. doi:10.25380/iastate.19686297
- Zemmels, J., VanderPlas, S., Hofmann, H. "A Study in Reproducibility: The Congruent Matching
  Cells Algorithm and cmcR Package." *The R Journal*, 2023. doi:10.32614/RJ-2023-014
- Zheng, X. A. *NIST Ballistics Toolmark Research Database.* National Institute of Standards and
  Technology. doi:10.18434/M32021
- Weller, T., Zheng, A., Thompson, R., Tulleners, F. "Confocal Microscopy Analysis of Breech
  Face Marks on Fired Cartridge Cases from Ten Consecutively Manufactured Pistol Slides."
  *Journal of Forensic Sciences*, 2012. (Verify the details against the original before citing.)

## Licence
MIT
