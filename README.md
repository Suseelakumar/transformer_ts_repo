# Advanced Time Series Forecasting with Attention-based Transformers

This repository contains a complete advanced-level project implementing a Transformer-based
multi-horizon time series forecasting system with a from-scratch self-attention implementation,
rigorous evaluation (MASE, SMAPE, RMSE), baselines (Naive, Prophet, XGBoost), and visualization.
It is designed as a student project deliverable and organized for reproducibility.

## Structure
- `src/` - core code (model, data, training, evaluation)
- `configs/` - example configuration files
- `notebooks/` - analysis & visualization notebooks (starter)
- `scripts/` - utility/run scripts
- `requirements.txt` - Python dependencies
- `demo/` - small synthetic dataset generator & example run

## Quickstart (local)
1. Create a conda env or virtualenv and install requirements:
   ```
   pip install -r requirements.txt
   ```
2. Run a quick demo (generates synthetic data + trains for a few epochs):
   ```
   python src/train.py --config configs/demo.yaml
   ```
3. Evaluate:
   ```
   python src/evaluate.py --checkpoint outputs/checkpoint_demo.pth --data demo/synthetic.csv
   ```

## Notes for grading
- Reproducibility: seeds are set; configs in `configs/`.
- Attention interpretation: attention maps saved as `.npz` for visualization.
- Ablations: tweak configs to remove positional encodings or change attention heads.

See the report template `report_template.md` for writing your submission.

