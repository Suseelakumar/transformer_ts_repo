import argparse, torch, yaml, os
import numpy as np, pandas as pd
from src.model import TimeSeriesTransformer
from src.dataset import SlidingWindowDataset
from src.metrics import mase, smape, rmse

def evaluate(checkpoint, data_csv, history=168, horizon=24):
    ck = torch.load(checkpoint, map_location='cpu')
    cfg = ck.get('cfg', {})
    model = TimeSeriesTransformer(input_dim=1, d_model=cfg.get('d_model',128),
                                  num_layers=cfg.get('num_layers',3),
                                  heads=cfg.get('num_heads',4),
                                  d_ff=cfg.get('ffn_dim',512),
                                  dropout=cfg.get('dropout',0.1),
                                  horizon=cfg.get('horizon',horizon))
    model.load_state_dict(ck['model_state'])
    model.eval()
    df = pd.read_csv(data_csv)
    series = df['y'].values
    ds = SlidingWindowDataset(series, history, horizon)
    if len(ds)==0:
        print('No windows available with given history/horizon on provided data.')
        return {}
    X = ds.X
    Y = ds.Y
    preds = []
    with torch.no_grad():
        for xb in X:
            xb_t = torch.tensor(xb.astype('float32')).unsqueeze(0)
            out, att = model(xb_t)
            preds.append(out.squeeze(0).numpy())
    preds = np.stack(preds)
    # aggregate metrics (flatten)
    mase_v = mase(Y.flatten(), preds.flatten(), y_train=series[:len(series)//2])
    smape_v = smape(Y, preds)
    rmse_v = rmse(Y, preds)
    print('MASE:', mase_v)
    print('SMAPE:', smape_v)
    print('RMSE:', rmse_v)
    return {'MASE': mase_v, 'SMAPE': smape_v, 'RMSE': rmse_v}

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data', required=True)
    args = p.parse_args()
    evaluate(args.checkpoint, args.data)
