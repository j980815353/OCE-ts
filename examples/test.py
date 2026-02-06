import argparse
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

plt.switch_backend("agg")

from models import DLinear
from loss.OrdinalCrossEntropyLoss import OrderedCrossEntropyLoss
from loss.hl_gauss import HLGaussLossFromSupport


class SeqDataset(Dataset):
    def __init__(self, series, seq_len, pred_len):
        self.series = series.astype(np.float32)
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self):
        return len(self.series) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        x = self.series[idx:idx + self.seq_len]
        y = self.series[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        return x[:, None], y[:, None]


def fetch_sp500(csv_path, start_date, end_date, refresh, no_download):
    if os.path.exists(csv_path) and (not refresh or no_download):
        print(f"Using local data: {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["date"])
        return df

    df = None
    try:
        import yfinance as yf
        df = yf.download(
            "^GSPC",
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )
    except Exception:
        df = None

    if df is None or df.empty:
        if os.path.exists(csv_path):
            print("Download failed; fallback to local data.")
            df = pd.read_csv(csv_path, parse_dates=["date"])
            return df
        stooq_url = "https://stooq.com/q/d/l/?s=^spx&i=d"
        try:
            df = pd.read_csv(stooq_url, parse_dates=["Date"])
        except Exception as exc:
            raise SystemExit(f"download failed (yfinance+stooq): {exc}")
        if df is None or df.empty:
            raise SystemExit("downloaded data is empty; check network or date range")
        df = df[["Date", "Close"]].rename(columns={"Date": "date", "Close": "close"})
    else:
        df = df.reset_index()
        df = df[["Date", "Close"]].rename(columns={"Date": "date", "Close": "close"})

    df = df.dropna()

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def build_model(seq_len, pred_len, num_bins, sigma, device):
    class Cfg:
        pass

    cfg = Cfg()
    cfg.seq_len = seq_len
    cfg.pred_len = pred_len
    cfg.individual = False
    cfg.enc_in = 1
    cfg.num_bins = num_bins
    cfg.sigma = sigma
    model = DLinear.Model(cfg).to(device)
    return model


def train_window(model, loader, pred_len, hlg_loss, device, lr, epochs):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = OrderedCrossEntropyLoss()

    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            target_probs = hlg_loss.transform_to_probs(batch_y)
            outputs = model(batch_x)
            outputs = outputs[:, -pred_len:, 0:, :]
            target_probs = target_probs[:, -pred_len:, 0:, :]

            loss = criterion(outputs, target_probs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


@torch.no_grad()
def predict_next(model, x_input, pred_len, hlg_loss, device, window_min, window_max):
    model.eval()
    eps = 1e-8
    x = torch.tensor(x_input, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
    x_norm = 2 * (x - window_min) / (window_max - window_min + eps) - 1

    probs = model(x_norm)
    probs = probs[:, -pred_len:, 0:, :]
    pred_norm = hlg_loss.transform_from_probs(probs)
    pred = (pred_norm + 1) * (window_max - window_min + eps) * 0.5 + window_min
    return pred.squeeze(-1).squeeze(0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=120)
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--train_window", type=int, default=756)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warm_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num_bins", type=int, default=45)
    parser.add_argument("--sigma", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--refresh_data", action="store_true")
    parser.add_argument("--no_warm_start", action="store_true")
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--data_dir", type=str, default="./dataset")
    parser.add_argument("--csv_name", type=str, default="sp500.csv")
    parser.add_argument("--start", type=str, default="")
    parser.add_argument("--end", type=str, default="")
    parser.add_argument("--no_download", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if args.use_gpu and torch.cuda.is_available() else "cpu")

    if args.start:
        start_date = args.start
    else:
        start_date = (datetime.today() - timedelta(days=365 * 5)).strftime("%Y-%m-%d")
    if args.end:
        end_date = args.end
    else:
        end_date = datetime.today().strftime("%Y-%m-%d")

    csv_path = os.path.join(args.data_dir, args.csv_name)
    df = fetch_sp500(csv_path, start_date, end_date, args.refresh_data, args.no_download)
    df = df.sort_values("date")
    df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
    df = df.dropna()
    print(f"Data range: {df['date'].min().date()} -> {df['date'].max().date()}  rows={len(df)}")

    if len(df) < args.train_window + args.pred_len:
        raise SystemExit("not enough data; adjust train_window or date range")

    if args.train_window < args.seq_len + args.pred_len:
        raise SystemExit("train_window must be >= seq_len + pred_len")

    dates = df["date"].to_numpy()
    values = df["close"].to_numpy().astype(np.float32)

    support = torch.linspace(-1, 1, args.num_bins + 1, device=device)
    hlg_loss = HLGaussLossFromSupport(support, sigma=args.sigma).to(device)

    max_start = len(values) - args.pred_len
    step_count = 0

    pred_sum = np.zeros_like(values, dtype=np.float64)
    pred_count = np.zeros_like(values, dtype=np.int64)
    model = None
    for t in range(args.train_window, max_start + 1, args.stride):
        window = values[t - args.train_window:t]
        window_min = window.min()
        window_max = window.max()
        eps = 1e-8
        window_norm = 2 * (window - window_min) / (window_max - window_min + eps) - 1
        ds = SeqDataset(window_norm, args.seq_len, args.pred_len)
        if len(ds) <= 0:
            continue
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

        if model is None or args.no_warm_start:
            model = build_model(args.seq_len, args.pred_len, args.num_bins, args.sigma, device)
            train_epochs = args.epochs
        else:
            train_epochs = args.warm_epochs
        train_window(model, loader, args.pred_len, hlg_loss, device, args.lr, train_epochs)

        x_input = values[t - args.seq_len:t]
        window_min_t = np.float32(window_min)
        window_max_t = np.float32(window_max)
        pred = predict_next(model, x_input, args.pred_len, hlg_loss, device, window_min_t, window_max_t)
        for i in range(args.pred_len):
            idx = t + i
            pred_sum[idx] += float(pred[i])
            pred_count[idx] += 1

        step_count += 1
        if args.log_every > 0 and step_count % args.log_every == 0:
            print(f"step={step_count} train_end={dates[t - 1]} pred_end={dates[t + args.pred_len - 1]}")
        if args.max_steps > 0 and step_count >= args.max_steps:
            break

    mask = pred_count > 0
    pred_avg = pred_sum[mask] / pred_count[mask]
    true_avg = values[mask]
    dates_avg = dates[mask]

    out_dir = "./results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sp500_rolling.csv")
    out_df = pd.DataFrame({
        "pred_date": dates_avg,
        "pred_close": pred_avg,
        "true_close": true_avg,
        "n_preds": pred_count[mask],
    })
    out_df = out_df.sort_values("pred_date")
    out_df.to_csv(out_path, index=False)

    y_true = out_df["true_close"].to_numpy()
    y_pred = out_df["pred_close"].to_numpy()
    mae = np.mean(np.abs(y_pred - y_true))
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = np.sqrt(mse)

    dates_plot = pd.to_datetime(out_df["pred_date"])
    plot_path = os.path.join(out_dir, "sp500_rolling_plot.png")
    plt.figure(figsize=(12, 6))
    plt.plot(dates_plot, y_true, label="Truth", linewidth=1)
    plt.plot(dates_plot, y_pred, label="Pred", linewidth=1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print(f"Saved: {out_path}")
    print(f"Saved: {plot_path}")
    print(f"MAE={mae:.6f} MSE={mse:.6f} RMSE={rmse:.6f}")


if __name__ == "__main__":
    main()
