# Where Should Permanent-Water Information Enter Sentinel-1 Flood Mapping?

Code, split files and per-run metrics for a study of how knowledge of permanent water should be given to a Sentinel-1
flood segmenter: as a pre-event image, as a static map input, or as a rule applied to the predictions.

Tanvir Bin Zahid and Samiha Islam Diba, North South University, Dhaka, Bangladesh

## The problem

In a single SAR image, a flooded field and a lake look the same: both are smooth water surfaces that return little
signal. A flood model therefore needs outside knowledge of where water normally is. That knowledge can come from two
sources (a pre-event Sentinel-1 image, or a static water map such as ESA WorldCover) and enter through two mechanisms
(a learned input, or a rule applied after prediction). This repository compares them.

<p align="center"><img src="docs/designs.png" width="760" alt="The designs compared"></p>

| Design | Information source | How it enters | Retraining needed |
|---|---|---|---|
| Pre-event stacking, raw or brightness-matched | pre-event Sentinel-1 image | extra input channels | yes |
| Input conditioning | ESA WorldCover water | extra input channel | yes |
| Prediction-time suppression | ESA WorldCover water | flood logit set to -inf where the map shows water | no |
| Controls | wrong-chip, translated, water-matched and oracle maps | extra input channel | yes |

Every design is trained with 212 labelled chips and tested on three benchmarks with three classes (no water, permanent
water, flood):

- **Kuro Siwo**: official split with 7 seeds, and 5-fold event-grouped cross-validation over all 43 events
- **ImpactMesh-Flood**
- **GEOID-Flood**: test split, the test events never seen in training, and a held-out set of 9 newer floods

## Results in brief

1. **Best on average is not the same as most reliable.** On the GEOID-Flood test split, suppression improves 71 of 74
   events, conditioning 66, pre-event stacking 61 and matched stacking 57. On the 9 held-out floods, pre-event stacking
   gives the larger average gain.
2. **A brightness mismatch explains the pre-event failures on Kuro Siwo.** The raw pre-event image loses on events where
   dry land is more than 3 dB brighter or darker than in the event image. Shifting each event's pre-event image by the
   difference of 75th percentiles (no labels needed) leaves no event worse than the event-only model. This does not fix
   the GEOID-Flood failures.
3. **Map and pre-event image complement each other on GEOID-Flood, not on Kuro Siwo.**
4. **The gain comes from the map's location.** A map from the wrong place helps on no dataset, and the suppression gain
   shrinks as the map is shifted from 40 m to 640 m.

Kuro Siwo, 43-event cross-validation (flood-water IoU averaged over events; change against the event-only model with a
95% interval over events):

| Design | Mean event IoU | Change [95% interval] | Events improved | Worst event |
|---|---|---|---|---|
| Event image only | 0.401 | -- | -- | -- |
| + WorldCover suppression | 0.467 | +0.066 [+0.049, +0.085] | 40/43 | -0.025 |
| + WorldCover conditioning | 0.516 | +0.116 [+0.084, +0.151] | 37/43 | -0.067 |
| + Pre-event image, raw | 0.535 | +0.134 [+0.088, +0.177] | 37/43 | -0.299 |
| + Pre-event image, matched | 0.581 | +0.180 [+0.153, +0.208] | 43/43 | +0.005 |

<p align="center"><img src="docs/qualitative.png" width="900" alt="Five designs on five Kuro Siwo test chips"></p>

*The five designs on five Kuro Siwo test chips, picked by fixed rules (largest gain from suppression, largest gain from
conditioning, a brightness-mismatch event, largest loss from suppression, a typical chip). Numbers are flood-water IoU
for that chip.*

**Which to use.** A model that cannot be retrained: suppression. Retraining possible but no pre-event image:
conditioning. A pre-event image with a dry-land offset of at most 3 dB: matched stacking, plus suppression where the two
are complementary. Only chip-level statistics and a large offset: do not stack.

## What is in the repository

```
*.py, queue_*.sh   data preparation, training, evaluation and figure scripts (see MANIFEST.md)
results/           one JSON per training run (pooled and per-event confusion counts) and summary files
splits/            Kuro Siwo cross-validation folds, per-event matching shifts and the pre-event mask rule
docs/              images used in this README
```

The scripts sit in the root because they import each other and read paths relative to the working directory
(`dataset/`, `cache_*/`, `results_*/`). Datasets, caches and model checkpoints are not included.

## Setup

Python 3.12 and one CUDA GPU; every experiment ran on an 8 GB RTX 3050. Install PyTorch for your CUDA version, then

```bash
pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones used. ResNet-50 runs use non-deterministic cuDNN kernels, so repeated
runs differ by about 0.004 IoU. The SSL4EO-S12 MoCo ResNet-50 weights download through `torchgeo` and TerraMind through
`terratorch` on first use; set `HF_HUB_OFFLINE=1` once they are cached.

## Data

The datasets are not redistributed here. Each keeps its own licence; see its source.

| Dataset | Source | Preparation |
|---|---|---|
| Kuro Siwo (labelled GRD) | Hugging Face `orion-ai-lab/Kuro-Siwo-Webdataset` | `ks_download.py test_GRD`, `ks_cache2.py test_GRD`, `ks_worldcover.py test_GRD` |
| GEOID-Flood v1.0 | Hugging Face `links-ads/geoid-flood` (layers `s1grd` and `label`) into `dataset/geoid_flood/v1.0` | `geoid_build_cache.py`, `geoid_wc_download.py`, `geoid_wc_align.py` |
| ImpactMesh-Flood | Hugging Face `ibm-esa-geospatial/ImpactMesh-Flood` into `dataset/ImpactMesh-Flood/` | `im_meta.py`, `build_im_cache.py`, `im_worldcover.py`, `im_wc_trainval.py` |
| ESA WorldCover 2021 | public S3 bucket, fetched per tile by the scripts above | -- |

Notes on splits:

- Kuro Siwo's `test_GRD` folder holds all 43 events. `flood_ks.py` takes every split from it using the official event
  lists (27 training, 7 validation, 10 test) and ignores label value 3, as the official code does.
- GEOID-Flood's permanent-water layer is produced by a learned model, so it is used only as a label, never as an input.
- `ks_cv_folds.py` (seed 0), `ks_preshift.py`, `geoid_preshift.py` and `ks_premask_rule.py` regenerate the files in
  `splits/`; the copies used for the results are included.

## Running the experiments

Each training script trains one seed of one design and writes a JSON with pooled and per-event confusion counts,
including the suppressed variant. Finished runs are skipped, so a queue can be restarted after an interruption.
`run_low.py` starts a queue at low CPU priority, `run_watch.py` restarts a stalled job, and the GPU duty cycle is read
from `gpu_duty.txt` (default 0.65; write 1.0 for full speed).

| Experiment | Training | Analysis |
|---|---|---|
| Kuro Siwo, official split | `queue_ks.sh`; matched pre-event and oracle: `flood_ks.py --inp evprem\|evoracle --init moco --seed S` | `stats_tgrs.py` |
| Kuro Siwo, 43-event cross-validation | `queue_cv.sh` | `summ_cv.py` |
| GEOID-Flood | `queue_geoid.sh` (`flood_geoid.py`) | `summ_geoid.py`, `iso_geoid_unseen.py` |
| ImpactMesh-Flood | `flood_im3.py`, `flood_wcin.py` | `eval_sup_means.py` |
| Location controls, map error, label budget | `queue_tgrs.sh` | `eval_maperr.py`, `summ_tgrs.py` |
| Brightness matching | `match_select.py`, `ks_preshift.py` | `iso_match_ks.py` |
| Events 1111009 and EMSR273 | -- | `anomaly_diag.py A\|B` |
| Reliability with a 0.01 tolerance | -- | `tol_check.py` |
| TerraMind-base on Kuro Siwo | `flood_tm.py --inp ev\|evpre --seed S` | `summ_tm.py` |

Figures are written to `paper/figures_jstars/`:

| Figure | Script |
|---|---|
| Designs diagram | `fig25_placements2_jstars.py` |
| Location control and the two difficult events | `fig7_examples.py` |
| 43-event cross-validation | `fig28_cv_jstars.py` |
| Five designs on five chips | `queue_viz.sh` (saves seed-0 checkpoints), `viz_predict.py`, `fig6_qual.py` |
| Map error | `fig27_maperr_jstars.py` |
| GEOID-Flood IoU and per-event changes | `fig29_geoid_jstars.py`, `fig30_geoid_events_jstars.py` |

## Recomputing the statistics without data

The shipped metrics are enough to recompute the statistics. Copy them into the working directory (they are git-ignored
there) and run the summary scripts:

```bash
cp -r results/* splits/* .
python stats_tgrs.py    # Kuro Siwo official split: paired contrasts and event-level intervals
python summ_geoid.py    # GEOID-Flood
python summ_tgrs.py     # location controls, map error, label budget
python summ_tm.py       # TerraMind
python tol_check.py     # events improved / worsened beyond a tolerance
```

`summ_cv.py` (which also measures brightness offsets from the images) and `eval_sup_means.py` need the prepared
datasets.

The hypotheses for each round of experiments were written down before the runs. Comparisons beyond the planned primary
ones are reported with uncorrected p-values.

## Licence

The code is released under the MIT License (see [`LICENSE`](LICENSE)). Datasets, pretrained weights and ESA WorldCover
keep their own licences and are not included.
