# Kryptonite-2.0: Deep Learning on Synthetic High-Dimensional Classification

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.9-ee4c2c)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-f7931e)
![License](https://img.shields.io/badge/license-MIT-green)

> An applied-ML study benchmarking neural networks, kernel SVMs, and KNN on the **Kryptonite-2.0** benchmark — a family of synthetic binary-classification datasets whose decision surface becomes progressively harder as a hidden dimension parameter `n` increases from 10 to 20.

---

## What This Project Does

Three classification approaches are implemented, trained, and evaluated head-to-head on six difficulty tiers (`n ∈ {10, 12, 14, 16, 18, 20}`). The objective is not just to hit a target accuracy — it is to **characterise where each method breaks** and build a residual MLP that scales to the hardest tier.

**Core contributions:**

- **Residual MLP for the hardest tier** — a custom `KryptoniteNN` with stacked residual blocks, batch normalisation, and dropout-regularised FC layers; solves `n=20` at **96.9%** test accuracy (target: 75%)
- **Architecture switching** — the same training pipeline instantiates a deeper residual variant for `n≥20` and a lighter MLP for lower tiers, selected by the `n_dataset` constructor argument
- **Kernel-SVM baseline** — grid search over `C × γ` for both linear and RBF kernels; establishes that RBF SVMs saturate at `n=12` and collapse to chance by `n=16`
- **KNN baseline** — Euclidean + distance-weighted voting across `k ∈ [3,9]`; exposes the curse-of-dimensionality crossover near `n=14`
- **Reproducibility harness** — multi-seed retraining (`all_retrain_seeds.py`) writes CSV logs per `(n, seed)` with test loss / accuracy / hyperparameters, so that reported numbers are means over seeds rather than a single lucky run
- **Hidden-label generation** — `generate_hidden_labels.py` loads the best checkpoint per `n` and emits prediction arrays for the held-out evaluation set

---

## Results

Mean test accuracy across 10 seeds (neural net), best hyperparameters (SVM, KNN). All neural-network models clear the target by a wide margin; classical methods degrade sharply as `n` grows.

| `n` | Target | Neural Net | RBF-SVM | KNN (best `k`) |
|----:|-------:|-----------:|--------:|---------------:|
|  10 |   94%  |  **96.2%** |  96.2%  |  96.0%         |
|  12 |   93%  |  **95.8%** |  91.9%  |  92.8%         |
|  14 |   92%  |  **96.7%** |  74.5%  |  76.6%         |
|  16 |   91%  |  **94.8%** |  53.3%  |  53.1%         |
|  18 |   80%  |  **89.9%** |  50.5%  |  47.3%         |
|  20 |   75%  |  **96.9%** |  51.3%  |  49.0%         |

![NN accuracy vs dimension](plots/nn_accuracy_vs_dimension.png)

---

## Architecture

```mermaid
flowchart TD
    subgraph Data ["Datasets/ (.npy)"]
        Raw["kryptonite-{n}-X.npy<br/>kryptonite-{n}-y.npy"]
        Hidden["hidden-kryptonite-{n}-X.npy<br/>(held-out evaluation)"]
    end

    subgraph Prep ["Preprocessing"]
        NaN["NaN imputation<br/>(column-mean / class mode)"]
        Split["Stratified train / val / test<br/>(60 / 20 / 20)"]
        Norm["Min-max normalisation<br/>(fit on train only)"]
    end

    subgraph Models ["Training Scripts"]
        NN["scripts/NeuralNet/<br/>KryptoniteNN (residual MLP)<br/>BCEWithLogitsLoss + Adam"]
        SVM["scripts/SVM/<br/>GridSearchCV over (C, γ)<br/>Linear + RBF kernels"]
        KNN["scripts/KNN/<br/>Distance-weighted voting<br/>k ∈ [3, 9]"]
    end

    subgraph Artefacts ["Outputs"]
        Ckpt["models/NeuralNets/*.pth"]
        Params["models/SVM/*.json<br/>models/KNN/*.json"]
        Logs["logs/kryptonite_n{n}.log"]
        Seeds["results/retrain_seeds_results_*.csv"]
        Plots["plots/*.png"]
        Preds["hiddenlabels/hidden-kryptonite-{n}-y.npy"]
    end

    Raw --> NaN --> Split --> Norm
    Norm --> NN
    Norm --> SVM
    Norm --> KNN

    NN --> Ckpt
    NN --> Logs
    NN --> Seeds
    SVM --> Params
    KNN --> Params

    Ckpt --> Plots
    Seeds --> Plots
    Logs --> Plots

    Hidden --> Preds
    Ckpt -->|generate_hidden_labels.py| Preds
```

---

## Key Engineering Highlights

| Area | Detail |
|---|---|
| **Residual MLP** | For `n ≥ 20`, `KryptoniteNN` stacks six `ResidualBlock` modules with skip connections projected through `nn.Linear` when shapes differ — this fixes the vanishing-gradient plateau observed with a plain deep MLP at this tier |
| **Loss selection** | Uses `BCEWithLogitsLoss` with raw-logit outputs (no sigmoid inside the model) — numerically stabler than sigmoid + BCE, and makes downstream temperature scaling straightforward if needed |
| **Normalisation discipline** | `x_min`, `x_max` are computed **only on the training split** and re-applied to val / test, preventing the subtle leakage that inflates accuracy when practitioners normalise the full matrix first |
| **Reproducibility** | Seeds are set across `random`, `numpy`, `torch`, and CUDA (incl. `cudnn.deterministic`); each training run produces a timestamped checkpoint named with its test accuracy so runs can never silently overwrite |
| **Multi-seed evaluation** | `all_retrain_seeds.py` retrains each `n` across 10 seeds and writes a tidy CSV; reported headline numbers are seed-means, and per-seed variance is visible in `results/` |
| **Architecture switching** | The same `KryptoniteNN` class handles all tiers — the branch on `n_dataset` inside `__init__` keeps the training loop single-path while the model specialises per difficulty |
| **Batch-norm edge case** | `ResidualBlock.forward` guards `BatchNorm1d` against single-sample batches (`out.shape[0] > 1`) so inference-time single-row prediction doesn't crash |
| **Baselines that prove a point** | The SVM and KNN results aren't throwaway — they make the case that the dataset is not linearly separable past `n=12` and that distance-based methods can't close the gap, which motivates the MLP choice |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep learning | PyTorch 2.9 |
| Classical ML | scikit-learn 1.7 (SVC, KNN via custom impl., GridSearchCV) |
| Data | NumPy 2.3, pandas |
| Visualisation | matplotlib, seaborn |
| Notebooks | Jupyter |
| Training progress | tqdm |

---

## Project Structure

```text
.
├── Datasets/                     # Input .npy arrays — training + held-out features
├── scripts/
│   ├── NeuralNet/
│   │   ├── Kryptonite-NN-20.py        # Residual MLP for the hardest tier
│   │   ├── Kryptonite-NN-10->18.py    # Lighter MLP for n ∈ [10, 18]
│   │   ├── 20_retrain_seeds.py        # Multi-seed training for n = 20
│   │   ├── all_retrain_seeds.py       # Multi-seed training across all tiers
│   │   └── generate_hidden_labels.py  # Emit predictions for held-out set
│   ├── SVM/SVM_Kryptonite.py          # Linear + RBF SVM with grid search
│   ├── KNN/KNN_Kryptonite.py          # Distance-weighted KNN sweep over k
│   └── plot_logs.py                   # Parse training logs → plots
├── notebooks/
│   ├── NeuralNets/NN_Plots.ipynb      # NN analysis
│   ├── SVM/SVM_Plots.ipynb            # SVM analysis
│   ├── KNN/KNN_Plots.ipynb            # KNN analysis
│   └── Exploratory/                   # Early-exploration notebooks
├── models/
│   ├── SVM/svm_best_params.json       # Best SVM hyperparameters + test accuracies
│   └── KNN/knn_results.json           # Per-k validation accuracies across all tiers
├── logs/                              # Per-tier training logs (reference runs)
├── results/                           # Multi-seed experimental CSVs
├── plots/                             # Figures used in the README
├── requirements.txt
└── README.md

# Not version-controlled (see "Datasets and pretrained checkpoints" below):
#   Datasets/*.npy, models/NeuralNets/*.pth, hiddenlabels/*.npy
```

---

## Local Setup

```bash
# 1. Clone
git clone https://github.com/catalinatan/kryptonite-benchmark.git
cd kryptonite-benchmark

# 2. Virtual environment
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt
```

Tested on Python 3.10+ with PyTorch 2.9. CUDA is detected automatically; CPU-only runs work but are ~5x slower on the `n=20` tier.

### Datasets and pretrained checkpoints

Dataset `.npy` files and large model checkpoints are **not tracked in this repository** to keep it lightweight. Place them in the paths below before running training or evaluation:

```text
Datasets/
├── kryptonite-{n}-X.npy          # n ∈ {10, 12, 14, 16, 18, 20}
├── kryptonite-{n}-y.npy
└── hidden-kryptonite-{n}-X.npy   # held-out evaluation features

models/NeuralNets/*.pth           # optional: skip to regenerate via training scripts
hiddenlabels/*.npy                # optional: produced by generate_hidden_labels.py
```

Training scripts will regenerate checkpoints and predictions from the datasets. The SVM and KNN hyperparameter summaries in `models/SVM/` and `models/KNN/` *are* tracked, since they are small JSON and carry the reported results.

---

## Running

### Neural networks (best-performing method)

```bash
# Train the residual MLP on n = 20
python scripts/NeuralNet/Kryptonite-NN-20.py

# Train lighter MLPs on n ∈ [10, 18]
python scripts/NeuralNet/Kryptonite-NN-10->18.py

# Multi-seed retraining across every tier → results/retrain_seeds_results_*.csv
python scripts/NeuralNet/all_retrain_seeds.py

# Generate predictions on the held-out evaluation set
python scripts/NeuralNet/generate_hidden_labels.py
```

### Baselines

```bash
python scripts/SVM/SVM_Kryptonite.py
python scripts/KNN/KNN_Kryptonite.py
```

### Rebuild plots from logs

```bash
python scripts/plot_logs.py
```

### Analysis notebooks

```bash
jupyter notebook notebooks/NeuralNets/NN_Plots.ipynb
jupyter notebook notebooks/SVM/SVM_Plots.ipynb
jupyter notebook notebooks/KNN/KNN_Plots.ipynb
```

---

## Reproducibility

- Random seeds are fixed across `random`, `numpy`, and `torch` (CPU + CUDA)
- `cudnn.deterministic = True` and `cudnn.benchmark = False` in the NN scripts
- Checkpoints in `models/NeuralNets/` are named `kryptonite_n{n}_acc{test_acc}_{timestamp}.pth`; the accuracy is the raw test-set number so runs are self-describing
- Multi-seed training CSVs in `results/` let any claim in this README be verified row-by-row

---

## License

Released under the MIT License.
