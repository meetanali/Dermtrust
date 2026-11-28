# dermtrust

Code for the paper **"Beyond Accuracy: Lesion-Aware Evaluation, Conformal Prediction Sets and
Shift Detection for Dermoscopic Lesion Classification"** (Meetan Ali, Shamal AL-Dohuki,
Sawab Hussein, Shelan Mohammed Tahir, Rand Hasan and Dilovan Darweesh; submitted to ICAAIS 2027).

The pipeline trains a ResNet-50 on HAM10000 under a lesion-level and an image-level split and then
measures:

1. how much an image-level split inflates test performance (leakage), with a within-test-set control;
2. calibration (temperature scaling) and split conformal prediction sets (LAC, APS and
   class-conditional LAC), with coverage reported per diagnosis;
3. error detection and shift detection with four scores (MSP, energy, kNN distance, Mahalanobis),
   and an atypicality flag whose threshold is fixed on HAM10000 calibration images;
4. behavior on two external clinical image sets, DDI and DDI-2, by Fitzpatrick skin type and on
   images whose diagnosis maps to one of the seven HAM10000 classes.

Every number, table and figure in the paper is produced by `scripts/04_analyze.py` (one seed) and
`scripts/06_aggregate_seeds.py` (three seeds). The outputs of the three runs reported in the paper
are in `paper_results/`.

## Repository layout

| Path | Contents |
|---|---|
| `run_all.sh` | One command for the whole experiment (environment, splits, training, features, analysis) |
| `scripts/01_make_splits.py` | Shared lesion-disjoint test set; lesion-level and image-level train/val/cal splits |
| `scripts/02_train.py` | Training (same recipe for both split schemes) |
| `scripts/03_extract.py` | Logits and penultimate-layer embeddings for HAM10000, DDI and DDI-2 |
| `scripts/04_analyze.py` | All metrics, tables and figures for one seed |
| `scripts/06_aggregate_seeds.py` | Per-seed values, means, SDs and ranges over seeds |
| `scripts/prepare_ddi.py` | Builds a manifest for DDI or DDI-2 from its metadata file |
| `dermtrust/uq.py` | Calibration, conformal prediction, uncertainty scores and evaluation metrics |
| `dermtrust/label_maps.py` | Mapping of DDI/DDI-2 diagnoses to HAM10000 classes (also in `docs/diagnosis_mapping.csv`) |
| `configs/seed{0,1,2}/` | Training configuration and training log of every model in the paper |
| `paper_results/` | `results.json`, tables and figures of the three runs; `all_seeds/results.json` combines them; `splits/` lists the HAM10000 split of every image (image ID, lesion ID, class, split) |
| `tools/make_toy_data.py` | Synthetic data for testing the pipeline without the real datasets |

## Data

The datasets are not included. Download them from their providers and accept their terms.

| Dataset | Source | Put in |
|---|---|---|
| HAM10000 (required) | [Harvard Dataverse, doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T) or the ISIC Archive | `data/ham10000/` (metadata CSV and both image folders) |
| DDI (optional) | [Stanford AIMI Shared Datasets](https://aimi.stanford.edu/shared-datasets), research use agreement | `data/ddi/` (`ddi_metadata.csv` and images) |
| DDI-2 (optional) | Stanford AIMI Shared Datasets, research use agreement | `data/ddi2/` (`final_ddi2_asian_spreadsheet.csv` and images) |

Each folder under `data/` has a `PUT_FILES_HERE.txt` with the expected file names. The DDI and DDI-2
agreements do not allow redistributing the images; keep them local.

## Running

```bash
bash run_all.sh                 # seed 0
SEED=1 bash run_all.sh          # further seeds
SEED=2 bash run_all.sh
python scripts/06_aggregate_seeds.py --out results_all_seeds \
    results/results results_seed1/results results_seed2/results
```

`run_all.sh` creates a Python virtual environment, installs `requirements.txt`, checks the data,
and skips steps that are already finished, so it can be run again after an interruption. On macOS,
prefix it with `caffeinate -i` to keep the computer awake. Results for seed 0 are written to
`results/results/` (`results.json`, `tables/*.csv`, `figures/*.png|pdf`, `summary.md`).

The models in the paper were trained with PyTorch 2.15.0 on an Apple M4 Pro (MPS); each took
18–43 minutes (11–23 epochs before early stopping, see `configs/`). CUDA and CPU also work.

## Where each result in the paper comes from

| Paper item | Keys in `results.json` |
|---|---|
| Split sizes, leakage share (Sect. 3.1) | `N_*`, `LEAK_SHARED` |
| Table 2, in-scope counts | `INS_NC_*` |
| Table 3, effect of the split (three seeds) | `L_A_*`, `L_B_*`, `L_C_*` (`SA_` prefix in `all_seeds`) |
| Leakage gap and controls (Sect. 4.1) | `LEAK_INFL_*`, `LEAK_OV_GAP`, `LEAK_CLEAN_GAP`, `L_AO_*`, `L_AC_*` |
| Calibration (Sect. 4.2) | `CAL_*` |
| Table 4, conformal coverage and set size | `CP_*`, `CPC_*`, `CPS_*`, `CPQ_*`, `CP1_*` (one image per lesion) |
| Table 5, error and shift detection | `TY_*`, `TEST_ERR` |
| Table 6, atypicality flag (three seeds) | `FLAG_*` (kNN), `FLAGM_*` (Mahalanobis), `INS_FLAG*` |
| Fig. 1 | `figures/fig5_atypicality.png` |
| Table 7, external sets by skin type | `FST_*` |
| Table 8, in-scope external images | `INS_*`, `HAM_TEST_*` |
| Table 9, results per seed | `S0_*`, `S1_*`, `S2_*`, `SA_*` in `all_seeds/results.json` |

Keys ending in `_DDI2` refer to DDI-2; the same keys without the suffix refer to DDI.

## Method details

* **Splits.** 15% of lesions (stratified by class) form a test set shared by both protocols. The
  lesion-level protocol splits the remaining lesions 60/10/15 into training, validation and
  calibration; the image-level protocol splits the remaining images at random in the same proportions,
  including a held-out (leaky) test set.
* **Reproducing the splits.** `01_make_splits.py` is deterministic for a given seed and metadata file, so
  `run_all.sh` with `SEED=0, 1, 2` recreates the splits in `paper_results/splits/`.
* **Temperature scaling** is fitted on the validation set, so the conformal score is fixed before the
  calibration labels are used.
* **Conformal prediction** uses α = 0.10. HAM10000 coverage is averaged over 100 lesion-grouped
  half/half re-splits of the pooled calibration and test images; a sensitivity analysis keeps one
  random image per lesion in every re-split.
* **Scores.** MSP and energy come from the logits; the kNN distance (k = 12, Euclidean on
  ℓ2-normalized embeddings) and the Mahalanobis score (shared covariance with Ledoit–Wolf shrinkage)
  come from the penultimate layer, with the training set as reference.
* **Atypicality flag.** An image is flagged when its score exceeds the 95th percentile of the
  HAM10000 calibration scores; no external data are used for the threshold.
* **External sets.** The temperature and thresholds from HAM10000 are applied unchanged. Malignancy is
  scored as p(mel) + p(bcc) + p(akiec). The in-scope subset uses the mapping in
  `docs/diagnosis_mapping.csv`.

## Testing without the real data

```bash
python tools/make_toy_data.py --out data/toy
mkdir -p data/ham10000 data/ddi && cp -r data/toy/ham/* data/ham10000/ && cp -r data/toy/ddi/* data/ddi/
MIN_HAM=10 ARCH=resnet18 TRAIN_EXTRA="--no-pretrained --size 64 --epochs 1" EXTRACT_EXTRA="--size 64" bash run_all.sh
```

Toy results are meaningless; this only checks that the pipeline runs end to end.

## Citation

If you use this code, please cite the paper (full reference to be added on publication). See also
`CITATION.cff`.

## License

MIT; see `LICENSE`. The datasets keep their own licenses and terms of use.
