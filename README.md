# DATA304 Final Project

Review-to-product retrieval | 2022320074 | Kaggle team: korea-dt-70

## Results (development Recall@10)

| Method | R@10 |
|---|---:|
| BM25 | 21.90% |
| Dense LSA | 31.43% |
| Fine-tuned LSA | 38.73% |
| Initial hybrid | 60.70% |
| Unrestricted ranker | 62.93% |
| Final calibrated ensemble | **71.37%** |

The selected model applies a soft product-capacity prior motivated by distinct labeled products. The validation split was used for parameter selection; the figures are not Kaggle scores.

## Run

Linux x86-64, Python 3.12, 12 GB RAM and 20 GB disk space. The measured pretrained run used AVX-512 VNNI.

Download the [course release](https://drive.google.com/file/d/1vtGQnMpvHH_mGBs_fZvIOKK5yrLA5K0Q/view?usp=sharing).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt onnxruntime==1.23.2 tokenizers==0.22.1
python run_final.py /path/to/project_release.zip
```

Selected CSV: `.data304_work/results/calibrated_ensemble/2022320074_final.csv`.

Unrestricted alternative: `.data304_work/results/semantic_final/2022320074_final.csv`.

Use `--all-experiments` to run the historical model-selection experiments, or `--work path` to specify another empty working directory. The runner verifies the pinned semantic checkpoint, and the audit checks the final CSV structure, IDs and validation metrics.

Raw data, model weights and prediction caches are not committed.
