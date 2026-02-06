import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams.update({
    "font.size": 30,
    "axes.labelsize": 30,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 30,
    "axes.unicode_minus": False,
})


def load_data(bin_path, sigma_path):
    if not os.path.exists(bin_path):
        raise SystemExit(f"Input file not found: {bin_path}")
    if not os.path.exists(sigma_path):
        raise SystemExit(f"Input file not found: {sigma_path}")

    bin_df = pd.read_excel(bin_path)
    bin_df["datasets"] = bin_df["datasets"].fillna(method="ffill")
    bin_df["bin"] = bin_df["bin"].fillna(method="ffill")
    bin_df["bin"] = bin_df["bin"].astype(int)
    bin_df["pred"] = bin_df["pred"].astype(int)

    sigma_df = pd.read_excel(sigma_path)
    sigma_df["datasets"] = sigma_df["datasets"].fillna(method="ffill")
    sigma_df["sigma"] = sigma_df["sigma"].fillna(method="ffill")
    sigma_df["sigma"] = sigma_df["sigma"].astype(float)
    sigma_df["pred"] = sigma_df["pred"].astype(int)

    return bin_df, sigma_df


def plot_combined_mse(bin_df, sigma_df, output_dir, save):
    datasets = sorted(list(set(bin_df["datasets"].unique()) & set(sigma_df["datasets"].unique())))
    while len(datasets) < 4:
        datasets.append(None)

    pred_styles = {
        96: {"marker": "o", "color": "#E60000", "label": "Prediction length=96"},
        192: {"marker": "s", "color": "#0066FF", "label": "Prediction length=192"},
        336: {"marker": "^", "color": "#FF9900", "label": "Prediction length=336"},
        720: {"marker": "D", "color": "#9900FF", "label": "Prediction length=720"},
    }

    fig, axes = plt.subplots(2, 4, figsize=(28, 10))
    fig.subplots_adjust(bottom=0.2, wspace=0.3, hspace=0.5)

    for i, dataset in enumerate(datasets[:4]):
        ax = axes[0, i]
        if dataset is None:
            ax.axis("off")
            continue

        dataset_df = bin_df[bin_df["datasets"] == dataset]
        bin_values = sorted(dataset_df["bin"].unique())

        for pred, style in pred_styles.items():
            pred_df = dataset_df[dataset_df["pred"] == pred]
            if not pred_df.empty:
                ax.plot(
                    pred_df["bin"],
                    pred_df["MSE"],
                    marker=style["marker"],
                    color=style["color"],
                    linestyle="-",
                    linewidth=2,
                    markersize=7,
                    label=style["label"] if i == 0 else "",
                )

        ax.set_xlabel("Bin size", labelpad=8)
        ax.set_ylabel("MSE", labelpad=8)
        ax.set_title(f"{dataset}", pad=10)
        ax.set_xticks(bin_values)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.tick_params(axis="both", which="major", labelsize=14)

    for i, dataset in enumerate(datasets[:4]):
        ax = axes[1, i]
        if dataset is None:
            ax.axis("off")
            continue

        dataset_df = sigma_df[sigma_df["datasets"] == dataset]
        sigma_values = sorted(dataset_df["sigma"].unique())

        for pred, style in pred_styles.items():
            pred_df = dataset_df[dataset_df["pred"] == pred]
            if not pred_df.empty:
                ax.semilogx(
                    pred_df["sigma"],
                    pred_df["MSE"],
                    marker=style["marker"],
                    color=style["color"],
                    linestyle="-",
                    linewidth=2,
                    markersize=7,
                    label=style["label"] if i == 0 else "",
                )

        ax.set_xlabel("Sigma (log scale)", labelpad=8)
        ax.set_ylabel("MSE", labelpad=8)
        ax.set_title(f"{dataset}", pad=10)
        ax.set_xticks(sigma_values)
        ax.set_xticklabels([f"{s:.3f}" for s in sigma_values], fontsize=12)
        ax.grid(True, which="both", linestyle="--", alpha=0.6)
        ax.tick_params(axis="both", which="major", labelsize=14)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.025),
        frameon=True,
        fancybox=True,
        columnspacing=2.0,
    )

    if save:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, "combined_MSE_plots_double_column.png")
        plt.savefig(out_path, dpi=600, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=str, default="./data/bin.xlsx")
    parser.add_argument("--sigma", type=str, default="./data/sigma.xlsx")
    parser.add_argument("--output_dir", type=str, default="analysis_plots")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    bin_data, sigma_data = load_data(args.bin, args.sigma)
    plot_combined_mse(bin_data, sigma_data, args.output_dir, save=not args.show)


if __name__ == "__main__":
    main()
