import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class SlidingWindowDataset(Dataset):
    def __init__(self, series, history, horizon, transform=None):
        # series: 1D numpy or pandas series
        self.series = np.asarray(series, dtype=float)
        self.history = history
        self.horizon = horizon
        self.transform = transform
        self._build_windows()

    def _build_windows(self):
        n = len(self.series)
        X, Y = [], []
        for start in range(0, n - self.history - self.horizon + 1):
            x = self.series[start:start+self.history]
            y = self.series[start+self.history:start+self.history+self.horizon]
            X.append(x)
            Y.append(y)
        if len(X)==0:
            self.X = np.zeros((0, self.history))
            self.Y = np.zeros((0, self.horizon))
        else:
            self.X = np.stack(X)
            self.Y = np.stack(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.Y[idx]
        if self.transform:
            x, y = self.transform(x, y)
        return x.astype('float32'), y.astype('float32')
