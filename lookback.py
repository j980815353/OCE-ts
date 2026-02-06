import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
from itertools import cycle

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams.update({
    "font.size": 30,
    "axes.labelsize": 30,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 30,
    "axes.unicode_minus": False,
})

marker_list = ["D", "^", "s", "o"]
color_list = ["#FF0000", "#0000FF", "#FF00FF", "#00FF00"]

ett_pred_lengths = ["720", "336", "192", "96"]
ett_lookbacks = [48, 96, 192, 336, 504, 720]
target_datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]


def load_data(file_path, sheet_name):
    if not os.path.exists(file_path):
        raise SystemExit(f"Input file not found: {file_path}")
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    df["datasets"] = df["datasets"].str.strip()
    df["datasets"] = df["datasets"].fillna(method="ffill")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="./data/lookback.xlsx")
    parser.add_argument("--sheet", type=str, default="Sheet1")
    args = parser.parse_args()

    df = load_data(args.input, args.sheet)
    df_ett = df[df["datasets"].isin(target_datasets)]

    fig, axes = plt.subplots(2, 4, figsize=(28, 10), sharex=True)

    lines_legend = []
    labels_legend = []

    for idx, dataset in enumerate(target_datasets):
        df_ds = df_ett[df_ett["datasets"] == dataset]

        mse_table = pd.DataFrame(index=ett_pred_lengths, columns=ett_lookbacks)
        mae_table = pd.DataFrame(index=ett_pred_lengths, columns=ett_lookbacks)

        for i, pred_len in enumerate(ett_pred_lengths):
            window_col = df_ds.columns[1 + i * 3]
            mse_col = df_ds.columns[2 + i * 3]
            mae_col = df_ds.columns[3 + i * 3]

            for lb, mse, mae in zip(df_ds[window_col], df_ds[mse_col], df_ds[mae_col]):
                mse_table.at[pred_len, int(lb)] = mse
                mae_table.at[pred_len, int(lb)] = mae

        mse_table = mse_table.astype(float)
        mae_table = mae_table.astype(float)

        ax_mse = axes[0, idx]
        color_cycle = cycle(color_list)
        marker_cycle = cycle(marker_list)

        for pred_len in ett_pred_lengths:
            color = next(color_cycle)
            marker = next(marker_cycle)
            line, = ax_mse.plot(
                ett_lookbacks,
                mse_table.loc[pred_len],
                marker=marker,
                markersize=8,
                label=f"Prediction Length = {pred_len}",
                linewidth=2.5,
                color=color,
            )
            if idx == 0:
                lines_legend.append(line)
                labels_legend.append(f"Prediction Length = {pred_len}")
        ax_mse.set_title(f"{dataset} - MSE")
        ax_mse.grid(True, linestyle="--", alpha=0.6)
        if idx == 0:
            ax_mse.set_ylabel("MSE")
        ax_mse.set_xticks(ett_lookbacks)

        ax_mae = axes[1, idx]
        color_cycle = cycle(color_list)
        marker_cycle = cycle(marker_list)

        for pred_len in ett_pred_lengths:
            color = next(color_cycle)
            marker = next(marker_cycle)
            ax_mae.plot(
                ett_lookbacks,
                mae_table.loc[pred_len],
                marker=marker,
                markersize=8,
                linewidth=2.5,
                color=color,
            )
        ax_mae.set_title(f"{dataset} - MAE")
        ax_mae.grid(True, linestyle="--", alpha=0.6)
        if idx == 0:
            ax_mae.set_ylabel("MAE")
        ax_mae.set_xlabel("Lookback Window Size")
        ax_mae.set_xticks(ett_lookbacks)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.legend(
        lines_legend,
        labels_legend,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.01),
        frameon=True,
        fancybox=True,
        shadow=True,
    )
    plt.savefig("ETT_MSE_MAE_Combined.png", dpi=600, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
