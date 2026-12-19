# gunmatch: matching a cartridge case to the gun that fired it

Verification from 3D surface scans: given the breech-face impressions on two fired cartridge
cases, decide whether the **same gun** fired both. Two methods are compared on guns that were
never seen in training: a classical **rotation-correlation baseline** and a **Siamese ResNet-18**.

> **Research exercise, not casework evidence.** The data cover 11 pistol slides of one model,
> one ammunition type and one instrument. Nothing here validates a method for forensic use.

## Headline result

On held-out guns, the rotation-correlation baseline separates same-gun from different-gun pairs
essentially perfectly. A pretrained Siamese ResNet-18 trained on 9 guns fits its training guns
but is close to chance on unseen ones. The negative result for the network is reported as is.

| Method | Mean AUC, folds 1-4 | 95% CI over folds | TPR at 1% FPR | EER |
|---|---|---|---|---|
| Rotation-correlation baseline (masked) | **1.000** | not meaningful (see note) | **1.000** | **0.003** |
| Siamese ResNet-18 (pretrained) | 0.557 | 0.504 to 0.610 | 0.028 | 0.456 |
| Outline-only control network | 0.561 | 0.351 to 0.770 | n/a | n/a |

TPR at 1% FPR and EER are pooled over all 765 held-out pairs (360 same-gun, 405 different-gun).
Siamese scores come from a different network in each fold, so they are z-scored within each
fold before pooling, and the pooled Siamese operating points are approximate.

Notes on reading the table:

- Fold 0 was used to choose the Siamese configuration (it is the development fold), so the
  clean figure is the mean over folds 1-4. Over all five folds the Siamese mean is 0.573
  (95% CI 0.515 to 0.631).
- The baseline AUC is 1.000 on every fold, so a confidence interval over folds collapses to a
  point. Its pooled EER of 0.003 corresponds to roughly one error in 765 pairs, so 1.000 is a
  rounded figure and not a claim of perfection.
- The intervals use only 4 folds with 2 held-out guns each, so they are a guide and not
  precise inference.

Per-fold AUC (each fold tests on 2 guns the model never saw; 72 same-gun and 81 different-gun pairs):

| Fold | Test guns | Baseline | Siamese | Outline only |
|---|---|---|---|---|
| 0 (dev) | 5, 7 | 1.000 | 0.639 | 0.615 |
| 1 | 3, 8 | 1.000 | 0.575 | 0.691 |
| 2 | 4, 6 | 1.000 | 0.578 | 0.647 |
| 3 | 1, 10 | 1.000 | 0.507 | 0.497 |
| 4 | 2, 9 | 1.000 | 0.567 | 0.407 |

![AUC per fold](docs/per_fold_auc.png)

![Score distributions and pooled ROC](docs/report.png)

The Siamese panel uses scores standardised within each fold.

## What the baseline does

Scans of the same gun share tool marks, so one scan can be rotated and shifted until its marks
line up with the other's, and the best correlation is the score. Below, scan A is red and scan
B is cyan after alignment. Grey means the two agree.

![Cleaning pipeline](docs/pipeline.png)

| Same gun (score 0.71) | Different guns (score 0.14) |
|---|---|
| ![](docs/sweep_same.gif) | ![](docs/sweep_diff.gif) |

![Aligned same-gun pair](docs/match_same.png)

![Aligned different-gun pair](docs/match_diff.png)

These example pairs were fixed before looking at any results, not selected for appearance.

### A harder case

TW02-02 and TW02-03 are from the same gun but have only about 10-11% valid area each. The
baseline's strict overlap rule (at least 40% of the smaller scan) rejected the correct
alignment, and loosening it to 25% found it (score 0.71 at -24 degrees). A different-gun pair
with similarly sparse scans scores higher by chance (0.24), so the class gap narrows when two
scans share little data.

| Same gun | Different guns |
|---|---|
| ![](docs/hard/match_same.png) | ![](docs/hard/match_diff.png) |

## Data

- **Scans:** Weller (2012) P95 study from the NIST Ballistics Toolmark Research Database
  (doi:10.18434/M32021): cartridge cases fired from 11 Ruger P95 pistol slides. Ten slides are
  consecutively manufactured, so every different-gun pair among them is a hard negative. Slide
  11 was added afterwards and is not part of the consecutive set.
- **Redistribution and masks:** Zemmels, Hofmann and Vanderplas, *Zemmels et al. (2023)
  Cartridge Case Scans*, figshare, doi:10.25380/iastate.19686297 (CC-BY 4.0). It provides the
  X3P scans with hand-drawn breech-face masks, used here.
- **Size:** 95 scans, 11 guns, 9 scans per gun (5 for gun 11). One NanoFocus uSurf confocal
  microscope, 10x, 3.125 um per pixel, scans of about 1200 x 1250 pixels.
- **Naming:** `TW05-03` is gun 5, shot 3.

The NIST site's bulk download failed with server errors, so the figshare copy was used.
The Fadul (2011) scans in the same figshare archive were not used.

## Method

1. **Read** the X3P files (heights to micrometres, invalid points to NaN) and the annotation
   mask, with unit tests on a synthetic X3P.
2. **Clean:** keep the largest connected valid region, shrink it 60 um away from the rim,
   remove the tilt plane (fitted inside the mask), reject spikes (6 robust sigma), band-pass
   25-250 um using masked (normalised) convolution, crop a fixed physical window centred on the
   ring, block-average to 256 x 256 (15.6 um per pixel), and normalise. Usable area is only
   10-25% of each crop because the masks are partial crescents.
3. **Baseline:** normalised cross-correlation over rotation (coarse 4 degree steps, then 1
   degree) and shifts of up to 16 pixels, computed only on pixels valid in both scans, with a
   minimum-overlap rule (`min_frac`).
4. **Siamese network:** ImageNet-pretrained ResNet-18 with one input channel, a 64-dimensional
   L2-normalised embedding, contrastive loss (margin 1), AdamW (lr 3e-4, weight decay 1e-2),
   20 epochs of 256 pairs, batch size 32. Augmentation: rotation of up to 30 degrees, Gaussian
   noise, random disc erasing. The last epoch is reported, with no checkpoint picking. At test
   time each scan pair is scored as the minimum embedding distance over rotations of -24 to +24
   degrees.
5. **Evaluation:** leave-guns-out cross-validation with 5 folds over guns 1-10 (2 test guns per
   fold). Gun 11 is always in the training set. Pairs are formed only within a split, and tests
   assert that no gun appears on both sides.
6. **Controls:** a network that sees only the binary outline of the valid region (to test for an
   outline shortcut), and a correlation of the outlines alone.

## Findings

- **The baseline works on consecutively manufactured slides.** Same-gun pairs score a median of
  about 0.74 and different-gun pairs at most 0.26 on the pairs checked. Same-gun rotation
  offsets are small (median -1 degree, interquartile range -6 to 5), with outliers such as -24.
- **Baseline errors come from low overlap.** With the strict 40% overlap rule, two of 370
  same-gun pairs failed, both involving scans with only 10-13% valid area. One was recovered by
  loosening the rule. The sweep below shows the trade-off.
- **The Siamese network overfits and does not transfer.** Training AUC rises to 0.82-0.90 while
  test AUC on unseen guns stays at 0.51-0.58. On fold 3 test AUC fell from 0.60 to 0.51 as
  training AUC rose to 0.90.
- **Pretraining was necessary to learn at all.** On fold 0 a randomly initialised network stayed
  at training AUC about 0.55 after 20 epochs, versus 0.82 with ImageNet weights. Freezing the
  first layers changed nothing measurable (test AUC 0.63 against 0.64).
- **The outline carries some identity signal.** Correlating the binary outlines alone gives AUC
  0.705 on a sample of 1,170 pairs, so same-gun scans tend to have similar outlines. The
  texture-based baseline still separates the classes inside every outline-similarity band
  (AUC 0.97 to 1.00). The outline-only network scored the same as the texture network on unseen
  guns (0.561 against 0.557), so there is no evidence that the texture network learned
  transferable tool marks. That control network barely trained (training AUC 0.57-0.68), so
  this does not rule out outline leakage in a better-trained model.
- **Why the network probably fails is a hypothesis, not a result:** 9 training guns, partial
  crescent scans, and an embedding that must compress each scan without seeing the other.
  Speed is the network's one advantage: one forward pass per scan, against about 2 s per pair
  for the baseline on a laptop CPU.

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
- Each test fold has only 2 guns, so fold-level AUCs are noisy (the outline control ranged from
  0.41 to 0.69 across folds).
- Siamese settings were chosen on fold 0 using a few short runs (random init, pretrained,
  pretrained with frozen layers). Those runs were compared on one fold and cannot rank
  configurations reliably.
- Scans cover only 10-25% of the cropped area. The 60 um erosion step probably contributes: it
  turns every isolated dropout pixel into a diamond-shaped hole about 120 um across (visible in
  the right panel of the pipeline figure). This is a hypothesis I did not test. Filling small
  holes before eroding is a likely improvement left for future work, and would require
  re-running every result.
- The outline shortcut is probed but not eliminated.
- The baseline's scores of 1.000 reflect a sample of 800 of 4,095 different-gun pairs in the
  `min_frac` sweep and 405 different-gun pairs in the fold evaluation. Rare chance alignments
  that score high would show up with more pairs.
- Not validated for forensic use. The validity of firearm and toolmark identification is itself
  a subject of scientific debate, and error rates measured here say nothing about casework.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11. Everything below runs on CPU; the
five texture folds take about 1.5 hours, and the baseline on the held-out pairs about 25 minutes.

```bash
uv sync
uv run pytest -v                 # 15 tests

# data: download the Zemmels et al. archive from figshare and extract it to
# data/raw/zemmels/  (folders wellerMasked/, wellerProcessed/, fadulMasked/, ...)

uv run gunmatch manifest         # data/weller/manifest.csv + sanity checks
uv run gunmatch sheet            # raw contact sheet with mask outlines
uv run gunmatch clean            # cleaned scans -> data/weller/clean/
uv run gunmatch cleansheet       # cleaned scans, one row per gun

# baseline sweep on a sampled set of pairs
uv run gunmatch baseline-real --workers 4 --mask-control
uv run gunmatch baseline-real --workers 4 --min-frac 0.25 --out outputs/baseline_mf25.csv

# Siamese, one fold at a time (fold 0 is the dev fold)
uv run python -m gunmatch.train_real --only-fold 0 --epochs 20 --pairs 256 --pretrained --tag _pre
1..4 | ForEach-Object { uv run python -m gunmatch.train_real --only-fold $_ --epochs 20 --pairs 256 --pretrained --tag "_final_f$_" }

# outline-only control
0..4 | ForEach-Object { uv run python -m gunmatch.train_real --mode mask --scale 0.25 --only-fold $_ --epochs 20 --pairs 256 --pretrained --tag "_ctl_f$_" }

# final comparison, then figures
uv run python -m gunmatch.report
uv run python -m gunmatch.figures
uv run python -m gunmatch.figures --same TW02-02 TW02-03 --diff TW02-02 TW07-03 --out docs/hard --no-gifs
```

The `ForEach-Object` loops are PowerShell. On bash, use `for f in 1 2 3 4; do ...; done`.

Outputs go to `outputs/` and figures to `docs/`. A synthetic-data path (`gunmatch synth`,
`gunmatch baseline`, `gunmatch train`) validates the pipeline before the real data are used.

## Project layout

```
src/gunmatch/
  x3p.py          X3P reader (units, mask)
  manifest.py     scan -> gun table and sanity checks
  clean.py        tilt removal, masked band-pass, crop, normalise
  baseline.py     masked rotation-correlation baseline
  dataset.py      balanced pair sampler with augmentation
  model.py        Siamese ResNet-18 and contrastive loss
  splits.py       grouped-by-gun splits
  train_real.py   leave-guns-out training
  report.py       baseline vs network on identical held-out pairs
  figures.py      README figures and GIFs
  viz.py          contact sheets
  synthetic.py    synthetic guns for pipeline checks
tests/            15 tests (reader, cleaning, baseline, splits, folds, model)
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
  *Journal of Forensic Sciences*, 2012.

## Licence

Code: add a licence of your choice (for example MIT). Data: CC-BY 4.0 (Zemmels et al.) and NIST
open data terms, with attribution as above.
