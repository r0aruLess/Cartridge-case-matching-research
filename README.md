# gunmatch: matching cartridge cases to the gun that fired them
In this project, we are given 3D surface scans of the breech-face impressions on two fired
cartridge cases. So, our main task is to decide whether the same gun fired both. 

Two methods are compared on guns that were never seen in training: 
1) A classical rotation-correlation baseline
2) A Siamese ResNet-18.

NOTE: This is a research exercise for my understanding of AI mapping, not casework evidence.
NOTE 2: THIS README IS INCOMPLETE AND "TBD" Here means TO BE DETERMINED! this is an ongoing project

## Summary
- Data: 95 confocal scans from 11 Ruger P95 pistol slides (10 consecutively manufactured,
  plus one unrelated slide).
- Baseline: masked cross-correlation with a rotation and shift search. AUC about 1.0 on a
  sample of 1,170 pairs.
- Siamese network: TBD (AUC over folds 1-4: TBD, versus baseline TBD).
- Main finding: TBD (for example, "with 9 training guns the network fits the training guns
  but does not transfer, and the baseline is far stronger").

## What the baseline does

![Scan cleaning](docs/pipeline.png)

Rotation search for two scans from the same gun (left) and from different guns (right).
Red and cyan are the two scans. Grey means the tool marks agree.

| Same gun | Different guns |
|---|---|
| ![](docs/sweep_same.gif) | ![](docs/sweep_diff.gif) |

![Aligned same-gun pair](docs/match_same.png)
![Aligned different-gun pair](docs/match_diff.png)

## Results

![Per-fold AUC](docs/per_fold_auc.png)
![ROC and score distributions](docs/report.png)

## Results

Leave-guns-out cross-validation: 5 folds, 2 test guns per fold, slide 11 always in training.
Fold 0 was used to choose settings, so the clean figure is the mean over folds 1-4.

| Method | Mean AUC, folds 1-4 | 95% CI over folds | TPR at 1% FPR | EER |
|---|---|---|---|---|
| Baseline (masked correlation) | TBD | TBD | TBD | TBD |
| Siamese ResNet-18 (pretrained) | TBD | TBD | TBD | TBD |
| Mask outline only (shortcut control) | TBD | TBD | - | - |

Per-fold values and the pooled ROC curve are in `outputs/report/`. Intervals use 4 folds,
so they are wide. Scores from the Siamese network are standardised within each fold before
pooling, so the pooled operating points are approximate.

Baseline sensitivity to the minimum-overlap rule (1,170 pairs: 370 same-gun, 800 sampled
different-gun):

| min_frac | AUC | TPR at 1% FPR | Best different-gun score |
|---|---|---|---|
| 0.40 | 0.995 | 0.995 | 0.201 |
| 0.25 (used) | 1.000 | 1.000 | 0.255 |
| 0.10 | 0.999 | 0.995 | 0.306 |

The value 0.25 was chosen from this three-point sweep on the same pairs, so it is mildly
tuned on the evaluation data.

## Data

Weller (2012) P95 scans from the NIST Ballistics Toolmark Research Database, redistributed
with hand-drawn breech-face masks by Zemmels et al. (figshare, CC-BY 4.0,
doi:10.25380/iastate.19686297). NanoFocus uSurf confocal, 10x, 3.125 um per pixel.
Scans come as X3P files; filenames encode gun and shot (`TW05-03` is gun 5, shot 3).
Gun 11 was added afterwards and is not part of the consecutive set.

<img width="952" height="464" alt="image" src="https://github.com/user-attachments/assets/4f1bb60d-5230-4a86-9f43-dc3a4a4975a2" />

I first tried the NIST site directly (https://tsapps.nist.gov/nrbtd/), but its bulk download failed with server errors
after a few requests,

so the figshare copy was used instead (https://figshare.com/articles/dataset/Zemmels_et_al_2023_Cartridge_Case_Scans/19686297)
<img width="631" height="356" alt="image" src="https://github.com/user-attachments/assets/aaf1ae65-ac39-4d59-88f9-c80ea0e1a065" />

## Method

1. Read X3P (units to micrometres, NaN for invalid points) and the annotation mask.
2. Clean: keep the largest connected valid region, shrink it away from the rim, remove
   the tilt plane (fitted inside the mask), reject spikes, band-pass 25-250 um using
   masked (normalised) convolution, crop a fixed physical window around the ring centre,
   block-average to 256 x 256 (15.6 um per pixel), normalise.
3. Baseline: normalised cross-correlation over rotation (coarse then fine) and shifts of
   up to 16 pixels, computed only on pixels valid in both scans, with a minimum overlap.
4. Siamese: ImageNet-pretrained ResNet-18, 1 input channel, 64-dim L2-normalised embedding,
   contrastive loss (margin 1), rotation (+-30 degrees), noise and random-disc erasing
   augmentation, 20 epochs of 256 pairs, last epoch reported (no checkpoint picking).
   Test-time rotation search over +-24 degrees.

## Findings

- TBD: baseline versus network.
- Baseline failures were low-overlap pairs: scans with only 10-13% valid area. Loosening
  the overlap rule recovered one of them (TW02-02 / TW02-03).
- The outline of the valid region alone has some identity signal (mask-only AUC 0.705 on
  the baseline sample), so the network could partly shortcut. TBD: the control results.
- Same-gun rotation offsets are small (median -1 degree, IQR -6 to 5), with outliers
  (for example -24 degrees).
- Random-initialised ResNet-18 did not learn in 20 epochs on fold 0 (train AUC about 0.55);
  pretrained weights did (train AUC 0.82, test AUC 0.64).

## Limitations

- Only 11 guns from one pistol model, one ammunition type and one instrument. Results
  need not carry over to other models or instruments.
- Held-out sets are 2 guns per fold, so fold-level AUCs are noisy.
- Scans cover only 10-25% of the cropped area, because masks are partial crescents.
- The mask-based shortcut is controlled but not eliminated.
- Not validated for forensic use. Error rates here say nothing about casework.

## Reproduce

```bash
uv sync
uv run gunmatch manifest
uv run gunmatch clean
uv run gunmatch baseline-real --min-frac 0.25 --mask-control
uv run python -m gunmatch.train_real --pretrained --tag _final
uv run python -m gunmatch.report
uv run pytest
```

Raw data goes in `data/raw/zemmels/` (not included).

## Citation

Zemmels, J., Hofmann, H., Vanderplas, S. Cartridge case scans, figshare,
doi:10.25380/iastate.19686297. NIST Ballistics Toolmark Research Database,
doi:10.18434/M32021. Weller, T., Zheng, A., Thompson, R., Tulleners, F., "Confocal
microscopy analysis of breech face marks on fired cartridge cases from ten consecutively
manufactured pistol slides", Journal of Forensic Sciences (2012).
