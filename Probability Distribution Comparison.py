import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 20,
    "legend.fontsize": 15,
    "figure.titlesize": 16,
})


def original_loss(y_true, y_pred):
    epsilon = 1e-8
    return -np.sum(y_true * np.log10(y_pred + epsilon))


class OrderedCrossEntropyLoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred_probs, true_probs):
        pred_cumulative = torch.cumsum(pred_probs, dim=-1)
        true_cumulative = torch.cumsum(true_probs, dim=-1)

        pred_cumulative = torch.clamp(pred_cumulative, min=self.epsilon, max=1 - self.epsilon)
        true_cumulative = torch.clamp(true_cumulative, min=self.epsilon, max=1 - self.epsilon)

        loss = 0.0
        for c in range(pred_probs.shape[-1] - 1):
            p_true_le = true_cumulative[..., c]
            p_true_gt = 1 - p_true_le
            p_pred_le = pred_cumulative[..., c]
            loss_c = (
                p_true_le * torch.log(p_pred_le + self.epsilon)
                + p_true_gt * torch.log(1 - p_pred_le + self.epsilon)
            )
            loss -= loss_c.mean()
        return loss


true_dist = np.array([0.8, 0.1, 0.1])
pred_A = np.array([0.3, 0.5, 0.2])
pred_B = np.array([0.4, 0.1, 0.5])

ce_A = original_loss(true_dist, pred_A)
ce_B = original_loss(true_dist, pred_B)

criterion = OrderedCrossEntropyLoss()
true_tensor = torch.tensor(true_dist, dtype=torch.float32)
pred_A_tensor = torch.tensor(pred_A, dtype=torch.float32)
pred_B_tensor = torch.tensor(pred_B, dtype=torch.float32)

ord_A = criterion(pred_A_tensor, true_tensor).item()
ord_B = criterion(pred_B_tensor, true_tensor).item()


def overlap_area(p, q):
    return np.sum(np.minimum(p, q))


overlap_A = overlap_area(true_dist, pred_A)
overlap_B = overlap_area(true_dist, pred_B)

print("True distribution:", true_dist)
print("Prediction A:", pred_A)
print("Prediction B:", pred_B)
print("Original loss - A:", ce_A)
print("Original loss - B:", ce_B)
print("Ordered loss - A:", ord_A)
print("Ordered loss - B:", ord_B)
print("Overlap area - A:", overlap_A)
print("Overlap area - B:", overlap_B)


def plot_radar(true_dist, pred_A, pred_B):
    labels = ["Class 0", "Class 1", "Class 2"]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars + 1)

    def prepare(data):
        return np.concatenate([data, [data[0]]])

    true_r = prepare(true_dist)
    A_r = prepare(pred_A)
    B_r = prepare(pred_B)

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    ax.plot(angles, true_r, "g-", label="True", linewidth=2)
    ax.fill(angles, true_r, "g", alpha=0.2)

    ax.plot(angles, A_r, "b-", label="Pred A", linewidth=2)
    ax.fill(angles, A_r, "b", alpha=0.2)

    ax.plot(angles, B_r, "r-", label="Pred B", linewidth=2)
    ax.fill(angles, B_r, "r", alpha=0.2)

    ax.set_rticks([0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(0, 0.8)
    ax.set_thetagrids(np.degrees(angles[:-1]), labels)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.05))

    plt.tight_layout()
    plt.savefig("Probability_Distribution_Comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


plot_radar(true_dist, pred_A, pred_B)
