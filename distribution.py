import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "Times New Roman",
    "axes.unicode_minus": False,
    "font.size": 30,
    "axes.labelsize": 30,
    "xtick.labelsize": 30,
    "ytick.labelsize": 30,
    "legend.fontsize": 30,
    "axes.titlesize": 30,
})

data = []
distributions = ["truncated Gaussian", "T", "Laplacian"]
perd_lens = [96, 192, 336, 720]
datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]

values = [
    [0.341, 0.395, 0.197, 0.313, 0.195, 0.308, 0.118, 0.230],
    [0.416, 0.445, 0.248, 0.352, 0.279, 0.363, 0.167, 0.279],
    [0.491, 0.491, 0.313, 0.395, 0.372, 0.407, 0.211, 0.319],
    [0.547, 0.528, 0.379, 0.435, 0.479, 0.466, 0.277, 0.367],
    [0.357, 0.403, 0.196, 0.312, 0.196, 0.305, 0.118, 0.230],
    [0.429, 0.450, 0.248, 0.352, 0.280, 0.360, 0.164, 0.277],
    [0.504, 0.495, 0.313, 0.395, 0.362, 0.404, 0.209, 0.318],
    [0.557, 0.528, 0.379, 0.435, 0.465, 0.460, 0.282, 0.374],
    [0.355, 0.403, 0.197, 0.313, 0.198, 0.306, 0.119, 0.230],
    [0.427, 0.449, 0.248, 0.352, 0.294, 0.366, 0.168, 0.280],
    [0.505, 0.496, 0.313, 0.395, 0.373, 0.408, 0.211, 0.319],
    [0.557, 0.528, 0.379, 0.435, 0.479, 0.466, 0.297, 0.384],
]

index = 0
for dist in distributions:
    for perd in perd_lens:
        vals = values[index]
        for i, dataset in enumerate(datasets):
            data.append({
                "distribution": dist,
                "perd_len": perd,
                "dataset": dataset,
                "MSE": vals[2 * i],
                "MAE": vals[2 * i + 1],
            })
        index += 1

df = pd.DataFrame(data)

fig, axes = plt.subplots(2, 4, figsize=(28, 10), sharex=True, sharey="row")

mse_colors = ["#FF0000", "#0000FF", "#FF00FF"]
mae_colors = ["#00FF00", "#FFA500", "#808080"]

for row, metric in enumerate(["MSE", "MAE"]):
    global_max = df[metric].max() * 1.15

    for col, dataset in enumerate(datasets):
        ax = axes[row, col]
        dataset_data = df[df["dataset"] == dataset]
        pivot_data = dataset_data.pivot(index="perd_len", columns="distribution", values=metric)

        bar_width = 0.25
        x = np.arange(len(pivot_data))
        color_list = mse_colors if metric == "MSE" else mae_colors

        for j, dist in enumerate(distributions):
            x_pos = x + (j - 1) * bar_width
            ax.bar(
                x_pos,
                pivot_data[dist],
                width=bar_width,
                color=color_list[j],
                edgecolor="black",
                linewidth=2,
                label=dist if (row == 0 and col == 0) else "",
            )

        ax.set_title(dataset, fontsize=24, pad=15)
        ax.set_xlabel("Prediction Length", fontsize=24, labelpad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(pivot_data.index, fontsize=22)
        ax.grid(True, linestyle="--", alpha=0.7, linewidth=1.5)
        ax.set_ylim(0, global_max)

        if col == 0:
            ax.set_ylabel(metric, fontsize=24, labelpad=10)

        ax.tick_params(axis="both", length=8, width=2)

mse_handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in mse_colors]
mae_handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in mae_colors]
all_handles = mse_handles + mae_handles
all_labels = [
    f"{metric}_{dist}"
    for metric in ["MSE", "MAE"]
    for dist in distributions
]

fig.legend(
    all_handles,
    all_labels,
    fontsize=30,
    loc="lower center",
    ncol=3,
    bbox_to_anchor=(0.5, -0.09),
    frameon=True,
    fancybox=True,
    shadow=True,
    handlelength=3,
    handletextpad=1.5,
    columnspacing=5,
    borderaxespad=2,
)

plt.tight_layout(rect=[0, 0.08, 1, 0.95])
plt.subplots_adjust(hspace=0.35, wspace=0.15)

plt.savefig("MSE_MAE_combined_diff_colors.png", dpi=600, bbox_inches="tight")
plt.close()
