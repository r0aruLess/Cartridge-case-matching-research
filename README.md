## Can a computer tell which gun fired a bullet casing?

When a pistol fires, the empty brass casing is thrown back against the metal behind it, and that
metal leaves a tiny pattern pressed into the casing. Because of small machining marks, every gun
leaves a slightly different pattern, a bit like a fingerprint. Forensic examiners compare
casings under a microscope to judge whether two of them came from the same gun.

This project asks: **can software make that comparison from 3D scans of casings, and does a
neural network do it better than a simple classical method?**

> **This is a student research project, not forensic evidence.** It uses a small public dataset
> and says nothing about how reliable any method is in real casework.

**Full write-up:** [REPORT.md](REPORT.md) has the methods, experiments, statistics and error
analysis in the style of a short paper. This README is the plain-language version.

### The short answer

| | Result |
|---|---|
| A simple matching method (slide one scan over the other until the marks line up) | **Almost perfect** on guns it was tested on |
| A neural network trained to compare scans | **Barely better than guessing** on guns it had never seen |

I expected the neural network to do at least as well. It didn't, and this repo shows why that
is a real finding and not a bug: the network learned to recognise the specific guns it trained
on but did not learn what makes two casings "from the same gun" in general.

## What the data looks like

Each scan is a 3D height map of the base of one casing, about 4 mm across. The ring is the part
that touched the gun. The hole in the middle is where the firing pin hit.

![From raw scan to cleaned scan](docs/pipeline.png)

- **Left:** the raw scan, with the red outline hand-drawn by researchers to mark the useful ring.
- **Middle:** after cleaning, with the overall tilt and large-scale bumps removed so only the fine
  tool marks remain.
- **Right:** the part of the scan I could actually use (white). Often only a crescent of the ring
  survives.

The data is 95 scans from 11 pistols. Ten of those pistol slides were made consecutively on the
same machine, which makes them as similar to each other as possible. That is the hardest case for
telling guns apart.

## How the simple method works

Take two scans. Rotate one a little, slide it around, and measure how well the marks match. Keep
the best match. Same gun: the marks line up. Different guns: they never do.

Below, one scan is red and the other is cyan after the best alignment. **Grey means they agree.**

| Same gun (match score 0.71) | Different guns (match score 0.14) |
|---|---|
| ![](docs/sweep_same.gif) | ![](docs/sweep_diff.gif) |

The animation shows the rotation search. The curve on the right is the match score at each
angle: the same-gun pair has a clear peak, the different-gun pair never does.

![Aligned same-gun pair](docs/match_same.png)

![Aligned different-gun pair](docs/match_diff.png)

These two example pairs were chosen before I looked at any results, not picked because they
look good.

### A harder example

Two scans of the same gun can still be hard to match when most of the ring is missing. Here each
scan has only about 10% usable area, and the match score drops to 0.71, with a messier overlay.
The matching different-gun pair scores 0.24 by chance. The gap between "same" and "different"
shrinks when there is little to compare.

| Same gun | Different guns |
|---|---|
| ![](docs/hard/match_same.png) | ![](docs/hard/match_diff.png) |

## How I tested it fairly

The main risk in a project like this is fooling yourself. The network could simply memorise the
guns it was trained on and look great. So every test was done on **guns the method had never
seen**:

- The 11 guns were split into 5 groups. For each group, the network trained on the other guns
  and was tested on the two guns that were left out.
- Both methods were scored on exactly the same test pairs.
- I also built a "control" network that sees only the **outline** of the usable area and no
  tool marks at all. If it scores like the real network, then the real network is not learning
  tool marks.

**How to read the scores.** The score is called AUC. It is the chance that a randomly chosen
same-gun pair gets a higher score than a randomly chosen different-gun pair. **1.0 is perfect.
0.5 is a coin flip.**

| Method | Score on unseen guns (AUC) |
|---|---|
| Simple matching method | **1.000** |
| Neural network | 0.557 |
| Control: outline only | 0.561 |

![Score per test group](docs/per_fold_auc.png)

![Score distributions and ROC curve](docs/report.png)

In the left plot, the matching method puts same-gun pairs (orange) and different-gun pairs
(blue) in two clearly separate groups. In the middle plot, the network's scores overlap almost
completely. The right plot is the ROC curve: the further it bows toward the top-left corner, the
better. The blue line (simple method) is almost a perfect corner, and the orange line (network)
hugs the diagonal, which is what guessing looks like.

## What I learned

1. **The simple method was hard to beat.** It compares the two scans directly, so it needs no
   training data.
2. **The network memorised instead of learning.** On the guns it trained on, it scored 0.82 to
   0.90. On new guns it scored 0.51 to 0.58. More training made the gap worse.
3. **With only 9 training guns, there was too little variety to learn from.** That is my best
   explanation, but I did not prove it.
4. **The outline of a scan carries a little information by itself.** Scans from the same gun tend
   to have similar-shaped usable areas. This is a possible shortcut, and the control network was
   built to check for it. It found no evidence that the main network used it, though the control
   itself was weak.
5. **When the baseline fails, it fails for an understandable reason:** too little of the casing
   is visible, not some mystery.

## Limits you should know about

- Only 11 guns, one pistol model, one type of ammunition and one microscope. Results may not carry
  over to other guns.
- Each test group has just 2 guns, so individual numbers are noisy. I report the average over
  groups and give a rough range.
- I chose some of the network's settings by looking at one test group, which means that group
  is slightly "used up". I report the other four groups separately for that reason.
- I chose the matching method's overlap threshold from a small test on similar data, so its
  near-perfect score is slightly flattering.
- Not tested for real forensic use. Whether comparing marks on casings is reliable enough for
  court is itself an ongoing scientific debate.

---

# Technical details

Everything above is a summary. Below is what a reader who wants to check or reproduce the work
needs.

<details>
<summary><b>Glossary</b></summary>

- **Breech face:** the part of the gun the casing is pressed against when firing.
- **Consecutively manufactured slides:** parts cut one after another on the same machine, so
  their tool marks are as similar as possible.
- **X3P:** a standard file format for 3D surface scans.
- **Band-pass filter:** keeps marks of a chosen size range (here 25 to 250 micrometres) and
  removes the rest.
- **Siamese network:** one neural network applied to both scans, whose outputs are compared. If
  the outputs are close, it says "same gun".
- **Contrastive loss:** the training rule that pulls same-gun outputs together and pushes
  different-gun outputs apart.
- **AUC, ROC, EER, TPR at 1% FPR:** measures of how well a score separates the two classes. AUC
  is explained above. EER is the error rate where false alarms and misses are equal (0 is
  perfect, 0.5 is guessing). TPR at 1% FPR is the share of same-gun pairs found while allowing
  only 1% false alarms.
- **Held-out / unseen guns:** guns whose scans were never used in training.

</details>

<details>
<summary><b>Full results table</b></summary>

Leave-guns-out cross-validation: 5 folds over guns 1 to 10, 2 test guns per fold, gun 11 always
in training. Fold 0 was used to choose the Siamese settings, so the clean figure is the mean
over folds 1 to 4.

| Method | Mean AUC, folds 1-4 | 95% CI over folds | TPR at 1% FPR | EER |
|---|---|---|---|---|
| Rotation-correlation baseline (masked) | **1.000** | not meaningful | **1.000** | **0.003** |
| Siamese ResNet-18 (pretrained) | 0.557 | 0.504 to 0.610 | 0.028 | 0.456 |
| Outline-only control network | 0.561 | 0.351 to 0.770 | n/a | n/a |

Per fold (each: 72 same-gun and 81 different-gun test pairs):

| Fold | Test guns | Baseline | Siamese | Outline only |
|---|---|---|---|---|
| 0 (dev) | 5, 7 | 1.000 | 0.639 | 0.615 |
| 1 | 3, 8 | 1.000 | 0.575 | 0.691 |
| 2 | 4, 6 | 1.000 | 0.578 | 0.647 |
| 3 | 1, 10 | 1.000 | 0.507 | 0.497 |
| 4 | 2, 9 | 1.000 | 0.567 | 0.407 |

Notes:

- TPR at 1% FPR and EER are pooled over all 765 held-out pairs (360 same-gun, 405
  different-gun). Each fold's network has its own score scale, so its scores are z-scored within
  the fold before pooling, and the pooled Siamese operating points are approximate.
- Over all five folds the Siamese mean is 0.573 (95% CI 0.515 to 0.631).
- The baseline AUC is 1.000 on every fold, so an interval over folds collapses to a point. Its
  pooled EER of 0.003 is roughly one error in 765 pairs, so 1.000 is rounded.
- Intervals are t-intervals over 4 folds. Treat them as a guide.

Baseline sensitivity to the minimum-overlap rule (1,170 pairs: 370 same-gun, 800 sampled
different-gun):

| `min_frac` | AUC | TPR at 1% FPR | Best different-gun score |
|---|---|---|---|
| 0.40 | 0.995 | 0.995 | 0.201 |
| **0.25 (used)** | 1.000 | 1.000 | 0.255 |
| 0.10 | 0.999 | 0.995 | 0.306 |

The value 0.25 was chosen from this three-point sweep on pairs that overlap the evaluation
pairs, so it is mildly tuned on evaluation data. The baseline has no trained parameters.

</details>

<details>
<summary><b>Detailed findings</b></summary>

- Same-gun pairs score a median of about 0.74. The highest different-gun score was 0.20 to 0.31
  depending on the overlap rule. Same-gun rotation offsets are small (median -1 degree,
  interquartile range -6 to 5), with outliers such as -24 degrees.
- Under the strict 40% rule, 2 of 370 same-gun pairs fell below the best different-gun score,
  both involving scans with only 10 to 13% valid area. One (TW02-02 / TW02-03) was recovered by
  loosening the rule.
- Siamese training AUC reaches 0.82 to 0.90 while test AUC stays at 0.51 to 0.58. On fold 3, test
  AUC fell from 0.60 to 0.51 while training AUC rose to 0.90.
- On fold 0 a randomly initialised network stayed at training AUC about 0.55 after 20 epochs,
  against 0.82 with ImageNet weights. Freezing the first layers changed nothing measurable (test
  AUC 0.63 against 0.64).
- Correlating the binary outlines alone gives AUC 0.705 on a sample of 1,170 pairs. The texture
  baseline still separates the classes inside every outline-similarity band (AUC 0.97 to 1.00).
  The outline-only network matched the texture network on unseen guns (0.561 against 0.557). The
  control barely trained (training AUC 0.57 to 0.68), so it does not rule out outline leakage in
  a better-trained model.
- Speed is the network's one advantage: one forward pass per scan, against roughly 0.4 to 2 s
  per pair of wall-clock time for the baseline (4 worker processes on a laptop CPU, varying with
  machine load).

</details>

<details>
<summary><b>Method</b></summary>

1. **Read** the X3P files (heights to micrometres, invalid points to NaN) and the annotation
   mask. A unit test builds a small synthetic X3P and checks the reader recovers it exactly.
2. **Clean:** keep the largest connected valid region and shrink it 60 um away from the rim,
   remove the tilt plane (fitted inside the mask), reject spikes (6 robust sigma), band-pass
   25 to 250 um with masked (normalised) convolution, crop a fixed physical window centred on
   the ring, block-average to 256 x 256 (15.6 um per pixel), and normalise.
3. **Baseline:** normalised cross-correlation over rotation (4 degree steps, then 1 degree) and
   shifts of up to 16 pixels, computed only on pixels valid in both scans, with a
   minimum-overlap rule (`min_frac`, 0.25 for the reported results).
4. **Siamese network:** ImageNet-pretrained ResNet-18 with one input channel, a 64-dimensional
   L2-normalised embedding, contrastive loss (margin 1), AdamW (learning rate 3e-4, weight decay
   1e-2), 20 epochs of 256 pairs, batch size 32. Augmentation: rotation up to 30 degrees,
   Gaussian noise, random disc erasing. The last epoch is reported, with no checkpoint picking.
   At test time a pair is scored by the smallest embedding distance over rotations of -24 to +24
   degrees.
5. **Evaluation:** leave-guns-out cross-validation. Pairs are formed only within a split, and
   tests assert that no gun appears on both sides.
6. **Controls:** a network that sees only the binary outline of the valid region, and a direct
   correlation of the outlines.

</details>

<details>
<summary><b>Data and sources</b></summary>

- **Scans:** the Weller (2012) P95 study from the NIST Ballistics Toolmark Research Database
  (doi:10.18434/M32021). 11 Ruger P95 pistol slides, 10 of them consecutively manufactured. Slide
  11 was added afterwards and is not part of the consecutive set.
- **Masks and redistribution:** Zemmels, Hofmann and Vanderplas, *Zemmels et al. (2023)
  Cartridge Case Scans*, figshare, doi:10.25380/iastate.19686297 (CC-BY 4.0).
- **Size:** 95 scans, 9 per gun (5 for gun 11). One NanoFocus uSurf confocal microscope, 10x,
  3.125 um per pixel, about 1200 x 1250 pixels per scan. Filenames such as `TW05-03` mean gun 5,
  shot 3.
- NIST's own bulk download returned server errors, so the figshare copy was used. The Fadul
  (2011) scans in the same archive were not used.

Citations:

- Zemmels, J., Hofmann, H., Vanderplas, S. *Zemmels et al. (2023) Cartridge Case Scans.*
  figshare. doi:10.25380/iastate.19686297
- Zemmels, J., VanderPlas, S., Hofmann, H. "A Study in Reproducibility: The Congruent Matching
  Cells Algorithm and cmcR Package." *The R Journal*, 2023. doi:10.32614/RJ-2023-014
- Zheng, X. A. *NIST Ballistics Toolmark Research Database.* National Institute of Standards and
  Technology. doi:10.18434/M32021
- Weller, T., Zheng, A., Thompson, R., Tulleners, F. "Confocal Microscopy Analysis of Breech
  Face Marks on Fired Cartridge Cases from Ten Consecutively Manufactured Pistol Slides."
  *Journal of Forensic Sciences*, 2012. (Verify the details against the original before citing.)

</details>

<details>
<summary><b>Technical limitations</b></summary>

- Siamese settings were chosen on fold 0 from a few short runs (random initialisation, pretrained,
  pretrained with frozen layers), compared on a single fold, so they cannot be ranked reliably.
- Scans cover only 10 to 25% of the cropped area. The 60 um erosion step probably contributes: it
  turns every isolated dropout pixel into a diamond-shaped hole about 120 um across (visible in
  the right panel of the pipeline figure). This is an untested hypothesis. Filling small holes
  before eroding is a likely improvement, and every result would need re-running.
- The outline shortcut is probed but not eliminated.
- The baseline's near-perfect scores rest on 405 different-gun pairs in the fold evaluation and
  800 sampled ones in the `min_frac` sweep, out of 4,095 possible. Rare chance alignments that
  score high would show up with more pairs.

</details>

<details>
<summary><b>Reproduce it</b></summary>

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

# Siamese, development fold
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

Outputs go to `outputs/` and figures to `docs/`.

</details>

<details>
<summary><b>Code layout</b></summary>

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

</details>

## Licence

Code: choose a licence (for example MIT) and add a `LICENSE` file. Data: CC-BY 4.0 (Zemmels et
al.) and NIST open data terms, with attribution as above.
- Weller, T., Zheng, A., Thompson, R., Tulleners, F. "Confocal Microscopy Analysis of Breech
  Face Marks on Fired Cartridge Cases from Ten Consecutively Manufactured Pistol Slides."
  *Journal of Forensic Sciences*, 2012. (Verify the details against the original before citing.)

## Licence
MIT
