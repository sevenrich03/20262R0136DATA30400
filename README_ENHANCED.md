# Enhanced submission (71.37% local Recall@10)

The original README and run.sh reproduce the first 60.70% system. To reproduce the enhanced system, extract the self-contained source bundle into this repository:

```bash
python3 enhanced_bundle.py --extract-only
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-enhanced.txt
bash run_enhanced.sh /path/to/project_release.zip
```

The bundle contains readable source modules only; it extracts the complete pipeline and ENHANCED.md. The script runs all experiments and verifies the output CSVs. Use a clean clone (20 GB free disk and 12 GB RAM recommended).
- Main CSV: results/calibrated_ensemble/2022320074_final.csv
- Alternative without the empirical unique-product prior: results/semantic_final/2022320074_final.csv
- Full comparison: results/enhanced_audit.json

The reported 71.37% is measured on a fixed development split of 3,000 labeled groups, not on Kaggle. Selection of the capacity parameters uses that development split. The soft competition hypothesis is motivated by distinct training product IDs but is not a guaranteed property of the test set. The unrestricted variant is 62.93%.

No review text is sent to any external service. The allowed pretrained model is downloaded at a fixed revision and run locally. No additional datasets or external LLM calls are used.
