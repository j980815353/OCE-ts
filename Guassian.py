import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import truncnorm

plt.rcParams["font.family"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False


def plot_truncated_gaussian(li, wi, mu, sigma, ax, color, label):
    """
    Plot a truncated Gaussian on [li, li + wi].

    Parameters:
        li: left bound
        wi: width
        mu: mean (must be inside the interval)
        sigma: standard deviation
        ax: matplotlib axis
        color: line color
        label: legend label
    """
    a, b = (li - mu) / sigma, (li + wi - mu) / sigma
    x = np.linspace(li - 0.5 * wi, li + wi + 0.5 * wi, 1000)
    pdf = truncnorm.pdf(x, a, b, loc=mu, scale=sigma)
    ax.plot(x, pdf, color=color, linewidth=2, label=label)
    pdf_at_mu = truncnorm.pdf(mu, a, b, loc=mu, scale=sigma)
    ax.plot([mu, mu], [0, pdf_at_mu], color=color, linestyle='--', alpha=0.7)
    ax.axvline(x=li, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=li + wi, color='gray', linestyle=':', alpha=0.5)


def main():
    sigma = 0.2
    distributions = [
        {"li": 0, "wi": 1, "mu": 0.2, "color": "blue", "label": "Dist 1 (mu=0.2)"},
        {"li": 0, "wi": 1, "mu": 0.5, "color": "green", "label": "Dist 2 (mu=0.5)"},
        {"li": 0, "wi": 1, "mu": 0.8, "color": "red", "label": "Dist 3 (mu=0.8)"}
    ]

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    for dist in distributions:
        plot_truncated_gaussian(
            li=dist["li"],
            wi=dist["wi"],
            mu=dist["mu"],
            sigma=sigma,
            ax=ax,
            color=dist["color"],
            label=dist["label"]
        )

    plt.title('Truncated Gaussian on [0,1] (sigma=0.2)')
    plt.xlabel('x')
    plt.ylabel('Probability Density')
    plt.xlim(-0.2, 1.2)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
