# OCE-TS

## Example Test (Rolling Forecast)
This example runs a rolling forecast on S&P 500 daily close prices.

Install dependencies:

```bash
pip install -r requirements.txt
```

Recommended environment (Python 3.11):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the test (CPU by default):

```bash
python examples/test.py
```

Notes:
* If you already have local data, save it to `dataset/sp500.csv` with columns `date,close` and run with `--no_download`.
* Outputs are saved to `results/sp500_rolling.csv` and `results/sp500_rolling_plot.png`.

---

## Beyond MSE: Ordinal Cross-Entropy for Probabilistic Time Series Forecasting

OCE-TS is a probabilistic time series forecasting framework that replaces Mean Squared Error (MSE)
regression with an Ordinal Cross-Entropy (OCE) classification paradigm. The method provides more
stable optimization, improved robustness, and inherent uncertainty estimation across multiple
benchmark datasets.

---

## Features

* Probabilistic forecasting with uncertainty estimation
* Ordinal Cross-Entropy (OCE) loss to preserve temporal ordering
* Robust to noise and outliers
* Supports multiple datasets (ETTh, ETTm, Exchange, Weather, ILI, etc.)
* Lightweight backbone based on DLinear

---

## Environment and Requirements

This project was implemented in the following environment:

* Python 3.11
* PyTorch 2.1+ (CPU or CUDA build)
* GPU: NVIDIA RTX 4060
* CPU: Intel i7-14700F
* RAM: 16 GB

Install dependencies:

```bash
pip install -r requirements.txt
```

If you need a CPU-only PyTorch build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## Usage

Run (Train + Test):

```bash
python run_longExp.py
```

Repository layout (abridged):

* Da/ - Data augmentation or auxiliary data
* data_provider/ - Data loading and preprocessing
* dataset/ - Dataset files and utilities
* exp/ - Experiment manager (training/testing)
* layers/ - Model layers
* logs/ - Training logs
* loss/ - Loss functions (OCE, CE, Gaussian, etc.)
* models/ - Forecasting models (DLinear, OCE-TS modules)
* results/ - Result figures, MAE/MSE plots, tables
* scripts/ - Helper scripts / run scripts
* test_results/ - Saved test outputs
* utils/ - Utility functions
* distribution.py
* Gaussian.py
* lookback.py
* loss_compare.py
* ModelComparisonPlot.py
* noise.py
* OCE vs CE.py
* Parameter.py
* Probability Distribution Comparison.py
* run_longExp.py - Main entry script (train+test)
* sh.py
* result.txt
* *.png - Visualization images

---

## Results

Our method (OCE-TS) consistently outperforms strong baselines such as
Autoformer, DLinear, iTransformer, TimeXer, and TimeBridge across multiple datasets.

For detailed experimental results, tables, and comparisons, please refer to the paper.

---

## Citation

```bibtex
@misc{wang2025mseordinalcrossentropyprobabilistic,
    title={Beyond MSE: Ordinal Cross-Entropy for Probabilistic Time Series Forecasting},
    author={Jieting Wang and Huimei Shi and Feijiang Li and Xiaolei Shang},
    year={2025},
    eprint={2511.10200},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2511.10200},
}
```

---

## License

MIT License
