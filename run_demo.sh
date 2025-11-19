#!/usr/bin/env bash
python src/train.py --config configs/demo.yaml
python src/evaluate.py --checkpoint outputs/checkpoint_demo.pth --data demo/synthetic.csv
