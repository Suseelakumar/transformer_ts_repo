import argparse, yaml, os
import torch
from torch.utils.data import DataLoader
import numpy as np
from src.dataset import SlidingWindowDataset
from src.model import TimeSeriesTransformer
from src.utils import set_seed
from src.metrics import mase, smape, rmse
import pandas as pd

def generate_synthetic(n, seed=0):
    np.random.seed(seed)
    t = np.arange(n)
    trend = 0.01 * t
    seasonal = 2.0 * np.sin(2 * np.pi * t / 24.0)  # daily seasonality
    noise = 0.5 * np.random.randn(n)
    # regime shift
    regime = np.where(t > n//2, 3.0, 0.0)
    series = 10.0 + trend + seasonal + regime + noise
    return series

def save_demo_data(path, train_size, val_size, test_size, seed=0):
    total = train_size + val_size + test_size + 200
    s = generate_synthetic(total, seed=seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({'y': s}).to_csv(path, index=False)

def train(cfg):
    set_seed(cfg['seed'])
    # create demo data
    demo_fn = 'demo/synthetic.csv'
    save_demo_data(demo_fn, cfg['train_size'], cfg['val_size'], cfg['test_size'], seed=cfg['seed'])
    df = pd.read_csv(demo_fn)
    series = df['y'].values
    # split
    n = len(series)
    train_end = cfg['train_size']
    val_end = train_end + cfg['val_size']
    train_series = series[:train_end]
    val_series = series[train_end:val_end]
    test_series = series[val_end:val_end+cfg['test_size']]

    train_ds = SlidingWindowDataset(train_series, cfg['history_window'], cfg['horizon'])
    val_ds = SlidingWindowDataset(val_series, cfg['history_window'], cfg['horizon'])
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False)

    device = torch.device(cfg.get('device','cpu'))
    model = TimeSeriesTransformer(input_dim=1, d_model=cfg['d_model'],
                                  num_layers=cfg['num_layers'], heads=cfg['num_heads'],
                                  d_ff=cfg['ffn_dim'], dropout=cfg['dropout'],
                                  horizon=cfg['horizon']).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    best_val = float('inf')

    for epoch in range(1, cfg['epochs']+1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred, attn = model(xb)
            loss = torch.nn.functional.mse_loss(pred, yb)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            train_losses.append(loss.item())
        avg_train = sum(train_losses)/len(train_losses) if train_losses else 0.0
        # validation
        model.eval()
        val_losses = []
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred, attn = model(xb)
                val_losses.append(torch.nn.functional.mse_loss(pred, yb).item())
                preds.append(pred.cpu().numpy())
                trues.append(yb.cpu().numpy())
        avg_val = sum(val_losses)/len(val_losses) if val_losses else 0.0
        print(f'Epoch {epoch} Train MSE {avg_train:.6f} Val MSE {avg_val:.6f}')
        if avg_val < best_val:
            best_val = avg_val
            os.makedirs(os.path.dirname(cfg['save_path']), exist_ok=True)
            torch.save({
                'model_state': model.state_dict(),
                'cfg': cfg
            }, cfg['save_path'])
    print('Training complete. Best val MSE:', best_val)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    train(cfg)
