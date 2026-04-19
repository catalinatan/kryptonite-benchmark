#!/usr/bin/env python3
"""
Retrain models using best hyperparameters per dataset for multiple random seeds.

Usage examples:
  # Dry run to verify param extraction and flow
  python3 retrain_seeds.py --seeds 42 43 44 --dry-run

  # Full run (may take long)
  python3 retrain_seeds.py --seeds 42 43 44 45 46 47 48 49 50 --save-models

This script will:
 - try to extract `best_params` from `models/*.pth` files (if present),
 - fallback to parsing `logs/*.log` lines containing 'Best Params',
 - for each dataset (detected from `Datasets/`) and for each seed,
   it will split data using `random_state=seed`, compute min/max on train,
   normalize, instantiate a fresh model with the best params, train with
   early stopping, evaluate on test, and record results to CSV in `results/`.

The script includes a `--dry-run`/`--quick` mode to validate behavior
without performing long training runs.
"""
import argparse
import os
import re
import time
import csv
from datetime import datetime
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
import logging
import random

# ---------------------- Manual dataset selection ---------------------------
# If you want to hardcode which datasets to run, set `MANUAL_DATASETS` below.
# Examples:
#   MANUAL_DATASETS = [10, 12, 14, 16, 18]   # run these datasets only
#   MANUAL_DATASETS = [10, 12, 14, 16, 18, 20]  # includes 20
#   MANUAL_DATASETS = None  # enable auto-detection (then the script excludes 20 by default)
MANUAL_DATASETS = [10, 12, 14, 16, 18]


# ---------------------- Helper classes (copied/adapted) ---------------------
class KryptoniteNN(nn.Module):
    def __init__(self, input_size, hidden_size, n_dataset=12):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        layer2_size = max(hidden_size // 2, int(hidden_size * 0.6))
        layer3_size = max(hidden_size // 4, int(hidden_size * 0.4))
        layer4_size = max(hidden_size // 8, int(hidden_size * 0.2))

        self.layer1 = nn.Linear(self.input_size, self.hidden_size)
        self.bn1 = nn.BatchNorm1d(self.hidden_size)
        self.act1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)

        self.layer2 = nn.Linear(self.hidden_size, layer2_size)
        self.bn2 = nn.BatchNorm1d(layer2_size)
        self.act2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)

        self.layer3 = nn.Linear(layer2_size, layer3_size)
        self.bn3 = nn.BatchNorm1d(layer3_size)
        self.act3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.1)

        self.layer4 = nn.Linear(layer3_size, layer4_size)
        self.act4 = nn.ReLU()

        self.output_layer = nn.Linear(layer4_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.layer1(x)
        if x.shape[0] > 1:
            x = self.bn1(x)
        x = self.act1(x)
        x = self.dropout1(x)

        x = self.layer2(x)
        if x.shape[0] > 1:
            x = self.bn2(x)
        x = self.act2(x)
        x = self.dropout2(x)

        x = self.layer3(x)
        if x.shape[0] > 1:
            x = self.bn3(x)
        x = self.act3(x)
        x = self.dropout3(x)

        x = self.layer4(x)
        x = self.act4(x)

        x = self.output_layer(x)
        x = self.sigmoid(x)
        return x


class ModelTrain:
    def __init__(self, input_size, hidden_size, batch_size, n_epochs, learning_rate, optimizer, criterion, n_dataset=10, device=torch.device('cpu')):
        self.device = device
        self.model = KryptoniteNN(input_size, hidden_size, n_dataset).to(self.device)
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.criterion = criterion
        if optimizer == 'SGD':
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
        else:
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)

    def train(self, x_train, y_train, x_val, y_val, early_stopping_patience=15, verbose=True):
        train_dataset = TensorDataset(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        val_dataset = TensorDataset(x_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        best_loss = float('inf')
        best_weights = None
        patience_counter = 0

        for epoch in range(self.n_epochs):
            self.model.train()
            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                pred = self.model(x_batch)
                loss = self.criterion(pred, y_batch)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # validate
            self.model.eval()
            val_loss = 0.0
            total = 0
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    y_pred = self.model(x_batch)
                    val_loss += self.criterion(y_pred, y_batch).item() * x_batch.size(0)
                    total += x_batch.size(0)
            val_loss /= max(1, total)

            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        logging.getLogger().info(f"Early stopping at epoch {epoch+1}, best val loss {best_loss:.4f}")
                    break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)
        return best_loss


class ModelEvaluate:
    def __init__(self, model, criterion):
        self.model = model
        self.criterion = criterion

    def evaluate(self, x_test, y_test, batch_size=64):
        test_dataset = TensorDataset(x_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            # move batches to same device as the model
            device = next(self.model.parameters()).device
            for x_batch, y_batch in test_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                y_pred = self.model(x_batch)
                total_loss += self.criterion(y_pred, y_batch).item() * x_batch.size(0)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += x_batch.size(0)
        avg_loss = total_loss / max(1, total)
        acc = correct / max(1, total)
        return avg_loss, acc


# ---------------------- Utility functions ----------------------------------
def find_datasets(data_dir='Datasets'):
    files = glob.glob(os.path.join(data_dir, 'kryptonite-*-X.npy'))
    ns = []
    for f in files:
        m = re.search(r'kryptonite-(\d+)-X\.npy', os.path.basename(f))
        if m:
            ns.append(int(m.group(1)))
    return sorted(ns)


def extract_best_params_from_model_file(n, models_dir='models'):
    pattern = os.path.join(models_dir, f'kryptonite_n{n}_*.pth')
    files = glob.glob(pattern)
    if not files:
        return None
    # pick newest
    files = sorted(files)
    path = files[-1]
    try:
        data = torch.load(path, map_location='cpu')
        if 'best_params' in data and data['best_params'] is not None:
            return data['best_params']
    except Exception:
        pass
    return None


def extract_best_params_from_logs(n, logs_dir='logs'):
    pattern = os.path.join(logs_dir, f'*n{n}_*.log')
    files = glob.glob(pattern)
    if not files:
        # try any file mentioning n= pattern
        files = glob.glob(os.path.join(logs_dir, '*.log'))
    best = None
    for p in sorted(files, reverse=True):
        try:
            with open(p, 'r') as fh:
                text = fh.read()
        except Exception:
            continue
        # look for lines like '=== Best Params: {..} ===' or 'Best Params:'
        m = re.search(r"Best Params:\s*(\{.*?\})", text, re.S)
        if m:
            try:
                d = eval(m.group(1))
                best = d
                break
            except Exception:
                continue
    return best


def minmax_normalize(tensor, minv, maxv, eps=1e-8):
    return (tensor - minv) / (maxv - minv + eps)


def unnormalize(tensor, minv, maxv):
    return tensor * (maxv - minv) + minv


# ---------------------- Main experiment flow --------------------------------
def main(args):
    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_csv = os.path.join('results', f'retrain_seeds_results_{timestamp}.csv')

    # configure logging
    os.makedirs('logs', exist_ok=True)
    # include script filename in the log filename for clarity
    script_name = os.path.splitext(os.path.basename(__file__))[0]
    log_filename = os.path.join('logs', f'{script_name}_{timestamp}.log')
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # clear existing handlers
    for h in root_logger.handlers[:]:
        root_logger.removeHandler(h)
    fh = logging.FileHandler(log_filename, mode='w')
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    root_logger.addHandler(fh)
    root_logger.addHandler(ch)

    logger = logging.getLogger(__name__)

    # Determine dataset list: priority
    # 1) CLI `--datasets` (if provided)
    # 2) MANUAL_DATASETS constant (if set in the file)
    # 3) auto-detect from Datasets/ and exclude n=20 by default
    if args.datasets is not None:
        ns = args.datasets
        logger.info('Using datasets from CLI: %s', ns)
    elif MANUAL_DATASETS is not None:
        ns = MANUAL_DATASETS
        logger.info('Using MANUAL_DATASETS from file: %s', ns)
    else:
        ns = find_datasets()
        # exclude dataset n=20 as requested
        ns = [n for n in ns if n != 20]
        if not ns:
            logger.error('No datasets found in Datasets/ after excluding n=20. Exiting.')
            return
        logger.info('Detected datasets (n) after excluding 20: %s', ns)

    # device selection
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    logger.info('Using device: %s', device)
    # deterministic cudnn for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # seeds provided
    seeds = args.seeds

    # Try to extract best params per dataset
    best_params_per_n = {}
    for n in ns:
        p = extract_best_params_from_model_file(n)
        if p is None:
            p = extract_best_params_from_logs(n)
        if p is None:
            logger.warning('No best_params found for n=%s. Using fallback defaults.', n)
            p = {'hidden_size': 256, 'batch_size': 32, 'n_epochs': 100, 'learning_rate': 0.001, 'optimizer': 'Adam', 'early_stopping_patience': 20}
        best_params_per_n[n] = p

    # Write header to CSV
    with open(results_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['dataset_n', 'seed', 'test_loss', 'test_acc', 'timestamp', 'hidden_size', 'batch_size', 'n_epochs', 'learning_rate', 'optimizer'])

    # Loop datasets and seeds
    for n in ns:
        Xf = os.path.join('Datasets', f'kryptonite-{n}-X.npy')
        yf = os.path.join('Datasets', f'kryptonite-{n}-y.npy')
        if not os.path.exists(Xf) or not os.path.exists(yf):
            logger.warning('Skipping n=%s: dataset files missing', n)
            continue

        X = np.load(Xf)
        y = np.load(yf)

        for seed in seeds:
            logger.info('=== n=%s, seed=%s ===', n, seed)
            # set seeds
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)

            # splits
            x_train, x_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.4, random_state=seed, stratify=y)
            x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)

            # convert to tensors
            x_train_t = torch.tensor(x_train, dtype=torch.float32)
            x_val_t = torch.tensor(x_val, dtype=torch.float32)
            x_test_t = torch.tensor(x_test, dtype=torch.float32)
            y_train_t = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
            y_val_t = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
            y_test_t = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

            # compute min/max from training data
            x_min = x_train_t.min(dim=0, keepdim=True).values
            x_max = x_train_t.max(dim=0, keepdim=True).values

            x_train_norm = minmax_normalize(x_train_t, x_min, x_max)
            x_val_norm = minmax_normalize(x_val_t, x_min, x_max)
            x_test_norm = minmax_normalize(x_test_t, x_min, x_max)

            # get params
            params = best_params_per_n.get(n)
            hidden_size = int(params.get('hidden_size', 256))
            batch_size = int(params.get('batch_size', 32))
            n_epochs = int(params.get('n_epochs', 100))
            learning_rate = float(params.get('learning_rate', 0.001))
            optimizer = params.get('optimizer', 'Adam')
            early_pat = int(params.get('early_stopping_patience', 20))

            logger.info('Using params: %s', {'hidden_size': hidden_size, 'batch_size': batch_size, 'n_epochs': n_epochs, 'learning_rate': learning_rate, 'optimizer': optimizer})

            if args.dry_run:
                # don't train; just record that we'd run
                logger.info('Dry-run: recording planned run for n=%s seed=%s', n, seed)
                with open(results_csv, 'a', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow([n, seed, 'DRYRUN', 'DRYRUN', datetime.now().isoformat(), hidden_size, batch_size, n_epochs, learning_rate, optimizer])
                continue

            # optionally quick mode to reduce epochs for verification
            run_epochs = n_epochs
            if args.quick:
                run_epochs = min(10, n_epochs)

            criterion = nn.BCELoss()
            trainer = ModelTrain(input_size=x_train_norm.shape[1], hidden_size=hidden_size, batch_size=batch_size, n_epochs=run_epochs, learning_rate=learning_rate, optimizer=optimizer, criterion=criterion, n_dataset=n, device=device)

            start = time.time()
            best_loss = trainer.train(x_train_norm, y_train_t, x_val_norm, y_val_t, early_stopping_patience=early_pat, verbose=True)
            elapsed = time.time() - start

            evaluator = ModelEvaluate(trainer.model, criterion)
            test_loss, test_acc = evaluator.evaluate(x_test_norm, y_test_t, batch_size=64)
            logger.info('n=%s, seed=%s -> test loss %.4f, acc %.4f (time %.1fs)', n, seed, test_loss, test_acc, elapsed)

            # save model if requested
            if args.save_models:
                os.makedirs('models_retrained', exist_ok=True)
                fname = os.path.join('models_retrained', f'kryptonite_n{n}_seed{seed}_acc{test_acc:.4f}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pth')
                torch.save({'model_state_dict': trainer.model.state_dict(), 'n_dataset': n, 'hidden_size': hidden_size, 'test_accuracy': test_acc, 'test_loss': test_loss, 'seed': seed, 'timestamp': datetime.now().isoformat()}, fname)
                logger.info('Saved retrained model to %s', fname)

            # append result
            with open(results_csv, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([n, seed, f"{test_loss:.6f}", f"{test_acc:.6f}", datetime.now().isoformat(), hidden_size, batch_size, n_epochs, learning_rate, optimizer])

    logger.info('Results saved to %s', results_csv)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46,47,48,49,50,51], help='List of random seeds to run')
    parser.add_argument('--dry-run', action='store_true', help='Do not perform training, only validate extraction and flow')
    parser.add_argument('--quick', action='store_true', help='Quick mode: limit epochs for faster verification')
    parser.add_argument('--save-models', action='store_true', help='Save retrained models into models_retrained/')
    parser.add_argument('--no-cuda', action='store_true', help='Disable CUDA even if available')
    parser.add_argument('--datasets', type=int, nargs='+', help='Manually specify dataset n values to run (overrides auto-detection). Example: --datasets 10 12 14')
    args = parser.parse_args()
    main(args)
