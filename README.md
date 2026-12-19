# Review-to-Product Retrieval

DATA304 — Big Data Analysis, Fall 2026

**Jaeyoung Kim | 2022320074 | korea-dt-70**

## Overview

This project identifies a product from five user reviews by retrieving and ranking candidates from a catalog of 50,000 products.

The proposed method combines lexical retrieval, dense retrieval, learning to rank, and review profile modeling.

## Pipeline

```text
Five Reviews + Product Catalog
              |
       Hybrid Retrieval
     (BM25, TF-IDF, E5)
              |
       160 Candidates
              |
      Learning to Rank
              |
        64 Candidates
              |
      Fine-grained Reranking
    (Text and Review Profiles)
              |
       Score Calibration
              |
      Top 10 Product IDs
```

## Results

Public Kaggle Recall@10:

| Method | Recall@10 |
|---|---:|
| BM25 | 0.37536 |
| Dense Retrieval | 0.64518 |
| Learning to Rank | 0.71004 |
| V1 | 0.84842 |
| V2 | 0.87189 |
| V3 | 0.87511 |
| **Final Model (V4)** | **0.88659** |

## Environment

- Linux with Python 3.13 (3.13.18 used for training)
- NVIDIA CUDA GPU with BF16 support (A100 40 GB used for training)
- CUDA-enabled PyTorch (2.14.1+cu130 in the original environment)
- C++17 compiler with OpenMP support (g++)
- Transformers, LightGBM, and other dependencies pinned in `requirements.txt`

Install the CUDA-enabled PyTorch build suitable for your driver first, then install dependencies:

```bash
pip install -r requirements.txt
```

## Reproduction

Place the original `project_release.zip` dataset in the repository root.

Check the environment and execution plan:

```bash
python run.py --check
python run.py --plan
```

Run the complete training and inference pipeline:

```bash
bash run.sh
```

The prediction file is generated at:

```text
run/v4/2022320074_final.csv
```

Random seeds are fixed for reproducibility. Results may vary slightly across hardware and software environments. Full retraining in a fresh environment has not yet been verified.

## LLM Usage

ChatGPT assisted with implementation, debugging, experiments, analysis, and report preparation. Training and inference use locally executed models. Course-specific LLM usage and authorship requirements apply.
