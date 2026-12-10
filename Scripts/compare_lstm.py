"""Compare a sequence LSTM with persistence on the same chronological folds.

Uses 168 hours of PM2.5 and weather history to predict PM2.5 at +1, +6 and
+24 hours. This is an experimental benchmark, not a replacement for the
feature-based models in train_temporal_models.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "Data" / "morocco_city_pollution_weather_hourly.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "Data" / "temporal_lstm_comparison.csv"
WEATHER = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
           "precipitation", "surface_pressure", "cloud_cover", "wind_speed_10m",
           "wind_direction_10m", "wind_gusts_10m", "shortwave_radiation"]


def folds(times: pd.Series, fraction: float, n_splits: int, horizon: int):
    unique = np.sort(pd.unique(times))
    start = max(1, int(len(unique) * (1 - fraction)))
    edges = np.linspace(start, len(unique), n_splits + 1).astype(int)
    gap = pd.Timedelta(hours=horizon)
    result = []
    for i in range(n_splits):
        a, b = edges[i], edges[i + 1]
        if a >= b:
            continue
        test_start = pd.Timestamp(unique[a])
        test_end = pd.Timestamp(unique[b]) if b < len(unique) else None
        result.append((i + 1, test_start - gap, test_start, test_end))
    return result


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, hidden: int = 48):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target", default="pm2_5_ug_m3")
    parser.add_argument("--group", default="city")
    parser.add_argument("--datetime", default="datetime_local")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 6, 24])
    parser.add_argument("--lookback", type=int, default=168)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--n-splits", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-stride", type=int, default=3,
                        help="Use every Nth chronological training origin to reduce redundant overlapping windows")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.input, low_memory=False)
    df[args.datetime] = pd.to_datetime(df[args.datetime], errors="coerce")
    features = [args.target] + [c for c in WEATHER if c in df.columns]
    if len(features) < 2:
        raise ValueError("Need target and at least one weather feature for LSTM.")

    # One continuous hourly sequence per city; incomplete weather rows are
    # excluded from examples so the input policy matches --require-weather.
    sequences = []
    for city, g in df.groupby(args.group, sort=False):
        g = g.sort_values(args.datetime).drop_duplicates(args.datetime).copy()
        g = g.set_index(args.datetime).asfreq("h")
        g[args.group] = city
        sequences.append(g.reset_index())
    df = pd.concat(sequences, ignore_index=True).sort_values([args.group, args.datetime])
    print(f"Rows: {len(df):,}; cities: {df[args.group].nunique()}; device: {device}; features: {features}", flush=True)

    # Store each valid sliding window once, indexed by its forecast origin.
    windows, origins, targets, persistence, window_groups = [], [], [], [], []
    values = df[features].to_numpy(dtype=np.float32)
    y = df[args.target].to_numpy(dtype=np.float32)
    times = df[args.datetime].to_numpy()
    groups = df[args.group].to_numpy()
    for city in pd.unique(groups):
        idx = np.flatnonzero(groups == city)
        for i in range(args.lookback - 1, len(idx)):
            end = idx[i]
            begin = end - args.lookback + 1
            if not np.isfinite(values[begin:end + 1]).all():
                continue
            windows.append(values[begin:end + 1])
            origins.append(times[end])
            targets.append(y[end])
            persistence.append(y[end])
            window_groups.append(city)
    X = np.asarray(windows, dtype=np.float32)
    origin = pd.to_datetime(np.asarray(origins))
    target_now = np.asarray(targets, dtype=np.float32)
    persistence = np.asarray(persistence, dtype=np.float32)
    window_groups = np.asarray(window_groups)
    print(f"Complete {args.lookback}h windows: {len(X):,}", flush=True)
    del windows

    all_rows = []
    for horizon in args.horizons:
        # Match row t to y(t+h) within each city.
        y_future = np.full(len(origin), np.nan, dtype=np.float32)
        for city in pd.unique(window_groups):
            source = df.loc[df[args.group] == city].set_index(args.datetime)[args.target]
            dest = window_groups == city
            want = origin[dest] + pd.Timedelta(hours=horizon)
            y_future[dest] = source.reindex(want).to_numpy(dtype=np.float32)
        valid = np.isfinite(y_future)
        for fold_id, train_end, test_start, test_end in folds(pd.Series(origin[valid]), args.test_fraction, args.n_splits, horizon):
            candidates = valid & (origin < train_end)
            train_mask = np.zeros(len(valid), dtype=bool)
            # Adjacent hourly windows share 167/168 inputs. Subsample training
            # origins while retaining every test origin and every city.
            for city in pd.unique(window_groups):
                city_rows = np.flatnonzero(candidates & (window_groups == city))
                train_mask[city_rows[::max(1, args.train_stride)]] = True
            test_mask = valid & (origin >= test_start)
            if test_end is not None:
                test_mask &= origin < test_end
            if train_mask.sum() < 200 or not test_mask.any():
                continue
            # Fit feature and target scaling on the training fold only.
            scaler = StandardScaler()
            scaler.fit(X[train_mask].reshape(-1, X.shape[-1]))
            Xtrain = scaler.transform(X[train_mask].reshape(-1, X.shape[-1])).reshape(-1, args.lookback, X.shape[-1])
            Xtest = scaler.transform(X[test_mask].reshape(-1, X.shape[-1])).reshape(-1, args.lookback, X.shape[-1])
            ym = float(y_future[train_mask].mean())
            ys = float(y_future[train_mask].std()) or 1.0
            yt = (y_future[train_mask] - ym) / ys
            torch.manual_seed(args.seed + horizon * 10 + fold_id)
            model = LSTMRegressor(X.shape[-1]).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.MSELoss()
            loader = DataLoader(TensorDataset(torch.from_numpy(Xtrain), torch.from_numpy(yt.astype(np.float32))),
                                batch_size=args.batch_size, shuffle=True)
            model.train()
            for _ in range(args.epochs):
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    loss_fn(model(xb), yb).backward()
                    optimizer.step()
            model.eval()
            preds = []
            with torch.no_grad():
                for start in range(0, len(Xtest), args.batch_size):
                    preds.append(model(torch.from_numpy(Xtest[start:start + args.batch_size]).to(device)).cpu().numpy())
            pred = np.maximum(np.concatenate(preds) * ys + ym, 0)
            ytst = y_future[test_mask]
            pers = persistence[test_mask]
            for name, p in (("Persistence", pers), ("LSTM", pred)):
                mae = mean_absolute_error(ytst, p)
                all_rows.append({"horizon_h": horizon, "fold": fold_id, "model": name,
                                 "n": len(ytst), "MAE": mae,
                                 "RMSE": float(np.sqrt(mean_squared_error(ytst, p))),
                                 "R2": float(r2_score(ytst, p)),
                                 "MAE_skill_vs_persistence": 1 - mae / mean_absolute_error(ytst, pers) if name != "Persistence" else 0.0,
                                 "lookback_h": args.lookback, "epochs": args.epochs,
                                 "train_stride": args.train_stride,
                                 "device": str(device)})
            print(f"h={horizon} fold={fold_id} train={train_mask.sum():,} test={test_mask.sum():,} "
                  f"LSTM MAE={all_rows[-1]['MAE']:.3f}", flush=True)
    out = pd.DataFrame(all_rows)
    if out.empty:
        raise RuntimeError("No fold produced predictions; check input and split settings.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    pooled = out.groupby(["horizon_h", "model"], as_index=False).agg(
        n=("n", "sum"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), R2=("R2", "mean"),
        MAE_skill_vs_persistence=("MAE_skill_vs_persistence", "mean"))
    print("\nMean metrics across folds (unweighted):")
    print(pooled.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Saved: {args.output}")
if __name__ == "__main__":
    main()
