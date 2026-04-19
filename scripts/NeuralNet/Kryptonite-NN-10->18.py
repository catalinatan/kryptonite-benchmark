import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import random

# ========================================
# SET RANDOM SEEDS FOR REPRODUCIBILITY
# ========================================
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)   # process-level hash determinism
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

n_values = [10, 12, 14, 16, 18]

# Min-max normalization functions
def minmax_normalize(tensor, minv, maxv, eps=1e-8):
    return (tensor - minv) / (maxv - minv + eps)

def unnormalize(tensor, minv, maxv):
    return tensor * (maxv - minv) + minv

datasets = {}
for n in n_values:
    # Load dataset
    X = np.load(f'Datasets/kryptonite-{n}-X.npy')
    y = np.load(f'Datasets/kryptonite-{n}-y.npy')

    print(f"\nLoaded dataset n={n}: X shape {X.shape}, y shape {y.shape}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")

    # Convert to tensors
    x_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

    # Split train / val / test
    x_train, x_temp, y_train, y_temp = train_test_split(
        x_tensor, y_tensor, test_size=0.4, random_state=42, stratify=y_tensor
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # Compute min/max from training data
    x_min = x_train.min(dim=0, keepdim=True).values
    x_max = x_train.max(dim=0, keepdim=True).values

    # Apply normalization
    x_train_norm = minmax_normalize(x_train, x_min, x_max)
    x_val_norm   = minmax_normalize(x_val, x_min, x_max)
    x_test_norm  = minmax_normalize(x_test, x_min, x_max)

    # Store normalized datasets
    datasets[n] = {
        "train": (x_train_norm, y_train),
        "val": (x_val_norm, y_val),
        "test": (x_test_norm, y_test)
    }

    print(f"Dataset n={n}: Train={len(x_train_norm)}, Val={len(x_val_norm)}, Test={len(x_test_norm)}")


# In[7]:


import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader
import copy

class KryptoniteNN(nn.Module):
    def __init__(self, input_size, hidden_size, n_dataset=10):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Scale architecture based on dataset complexity
        # Harder datasets (n=20) get more capacity
        complexity_factor = n_dataset / 10.0  # 1.0 for n=10, 2.0 for n=20

        # Deeper network with adaptive layer sizes
        layer2_size = max(hidden_size // 2, int(hidden_size * 0.6))
        layer3_size = max(hidden_size // 4, int(hidden_size * 0.4))
        layer4_size = max(hidden_size // 8, int(hidden_size * 0.2))

        # Layer parameters - now with 4 hidden layers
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
        self.sigmoid = nn.Sigmoid()  # Add sigmoid at output

    def forward(self, x):
        x = self.layer1(x)
        if x.shape[0] > 1:  # BatchNorm requires batch size > 1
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
        x = self.sigmoid(x)  # Apply sigmoid here
        return x

class ModelTrain:
    def __init__(self, input_size, hidden_size, batch_size, n_epochs, learning_rate, optimizer, criterion, n_dataset=10):
        self.model = KryptoniteNN(input_size, hidden_size, n_dataset)
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.criterion = criterion
        self.n_dataset = n_dataset

        if optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
        elif optimizer == "Adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)

    def train(self, x_train, y_train, x_val, y_val, early_stopping_patience=15, logger=None, verbose=True):
        # Create DataLoaders for efficient batching
        train_dataset = TensorDataset(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        val_dataset = TensorDataset(x_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        best_loss = float('inf')
        best_weights = copy.deepcopy(self.model.state_dict())
        patience_counter = 0

        for epoch in range(self.n_epochs):
            self.model.train()
            epoch_loss = 0.0

            # Use DataLoader for training
            for x_batch, y_batch in train_loader:
                predicted = self.model(x_batch)  # Already has sigmoid
                loss = self.criterion(predicted, y_batch)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            # Validation - use DataLoader
            self.model.eval()
            val_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    y_pred = self.model(x_batch)  # Already has sigmoid
                    val_loss += self.criterion(y_pred, y_batch).item() * x_batch.size(0)
                    preds = (y_pred >= 0.5).float()
                    correct += (preds == y_batch).sum().item()
                    total += y_batch.size(0)

            val_loss /= total
            acc = correct / total

            # Log progress every 10 epochs if verbose
            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch + 1}/{self.n_epochs} - Val Loss: {val_loss:.4f}, Val Acc: {acc:.4f}"
                if logger:
                    logger.info(msg)
                else:
                    print(msg)

            # Early stopping based on validation LOSS (lower is better)
            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    msg = f"Early stopping at epoch {epoch + 1} (best val loss: {best_loss:.4f})"
                    if logger:
                        logger.info(msg)
                    else:
                        print(msg)
                    break

        self.model.load_state_dict(best_weights)
        return best_loss

def params_tuning(param_grid, x_train, y_train, criterion, input_size, n_dataset=10):
    """
    Hyperparameter tuning using StratifiedKFold cross-validation.

    Args:
        param_grid: list of dicts, each dict contains hyperparameters to try
        x_train: training features (torch tensor, normalized)
        y_train: training labels (torch tensor, shape [N, 1])
        criterion: loss function
        input_size: number of input features
        n_dataset: dataset number (10, 12, 14, 16, 18, 20) for adaptive architecture

    Returns:
        best_params: dict with best hyperparameters
    """
    best_loss = float('inf')
    best_params = None

    # Convert to numpy for StratifiedKFold (needs 1D labels)
    x_np = x_train.numpy()
    y_np = y_train.numpy().flatten()

    for params in param_grid:
        fold_losses = []
        kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        print(f"\n--- Testing params: {params} ---")

        for fold_no, (train_idx, val_idx) in enumerate(kfold.split(x_np, y_np)):
            # Convert back to torch tensors
            x_train_fold = torch.from_numpy(x_np[train_idx]).float()
            y_train_fold = torch.from_numpy(y_np[train_idx]).float().reshape(-1, 1)
            x_val_fold = torch.from_numpy(x_np[val_idx]).float()
            y_val_fold = torch.from_numpy(y_np[val_idx]).float().reshape(-1, 1)

            # Create trainer with this config
            trainer = ModelTrain(
                input_size=input_size,
                hidden_size=params['hidden_size'],
                batch_size=params['batch_size'],
                n_epochs=params['n_epochs'],
                learning_rate=params['learning_rate'],
                optimizer=params['optimizer'],
                criterion=criterion,
                n_dataset=n_dataset)

            fold_loss = trainer.train(x_train_fold, y_train_fold, x_val_fold, y_val_fold, 
                                     early_stopping_patience=params.get('early_stopping_patience', 15))
            fold_losses.append(fold_loss)
            print(f"  Fold {fold_no+1}/3, Val Loss: {fold_loss:.4f}")

        avg_loss = np.mean(fold_losses)
        print(f"Average Val Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_params = params

    print(f"\n=== Best Params: {best_params} ===")
    print(f"=== Best Avg Validation Loss: {best_loss:.4f} ===")
    return best_params

class ModelEvaluate:
    def __init__(self, model, criterion):
        self.model = model
        self.criterion = criterion

    def evaluate(self, x_test, y_test, batch_size=64):
        # Use DataLoader for evaluation
        test_dataset = TensorDataset(x_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                y_pred = self.model(x_batch)  # Already has sigmoid
                total_loss += self.criterion(y_pred, y_batch).item() * x_batch.size(0)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

        avg_loss = total_loss / total
        acc = correct / total
        return avg_loss, acc

import time
from itertools import product
import torch
import torch.nn as nn
import logging
import os
from datetime import datetime

# ========================================
# USER SETTINGS
# ========================================
USE_HYPERPARAMETER_TUNING = True   # Keep your tuning code
EARLY_STOPPING_PATIENCE = 20  # Increased from 10
SAMPLE_PREDICTIONS = 10

# Create directories for logs and models
os.makedirs('logs', exist_ok=True)
os.makedirs('models', exist_ok=True)

trained_models = {}  # to store trainer/model per n

for n in n_values:
    # ========================================
    # SETUP LOGGING FOR THIS DATASET
    # ========================================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'logs/kryptonite_n{n}_{timestamp}.log'

    # Create logger for this dataset
    logger = logging.getLogger(f'kryptonite_n{n}')
    logger.setLevel(logging.INFO)
    logger.handlers = []  # Clear any existing handlers

    # File handler
    fh = logging.FileHandler(log_filename, mode='w')
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info("="*60)
    logger.info(f"TRAINING + EVALUATION FOR n={n}")
    logger.info("="*60)

    # Load normalized splits
    x_train_norm, y_train = datasets[n]["train"]
    x_val_norm, y_val     = datasets[n]["val"]
    x_test_norm, y_test   = datasets[n]["test"]

    # Compute input size for this dataset
    input_size = x_train_norm.shape[1]
    # Use BCELoss since sigmoid is now in the model
    criterion = nn.BCELoss()

    logger.info(f"Dataset n={n} loaded")
    logger.info(f"Input size: {input_size}")
    logger.info(f"Train samples: {len(x_train_norm)}, Val: {len(x_val_norm)}, Test: {len(x_test_norm)}")

    # ========================================
    # HYPERPARAMETER TUNING OR FIXED CONFIG
    # ========================================
    if USE_HYPERPARAMETER_TUNING:
        logger.info("=== HYPERPARAMETER TUNING MODE ===")

        # Define hyperparameter grid - adaptive to dataset complexity
        # Harder datasets get larger hidden sizes
        base_hidden_sizes = [128, 256, 512]
        if n >= 16:
            base_hidden_sizes = [256, 512, 768]  # Larger for harder datasets

        param_grid_dict = {
            'n_epochs': [100, 150],  # Increased epochs
            'batch_size': [32, 64],  # Reduced options for faster search
            'learning_rate': [0.001, 0.0005],  # Lower learning rates
            'hidden_size': base_hidden_sizes,
            'optimizer': ['Adam'],  # Focus on Adam
            'early_stopping_patience': [20, 25]  # Adaptive patience
        }

        # Generate all combinations
        keys = param_grid_dict.keys()
        values = param_grid_dict.values()
        param_grid = [dict(zip(keys, combo)) for combo in product(*values)]

        logger.info(f"Total configurations to test: {len(param_grid)}")
        logger.info(f"Dataset complexity factor: {n/10:.1f}x")

        # Run tuning with logging
        start = time.time()

        # Modified params_tuning to use logger
        best_loss = float('inf')
        best_params = None

        # Convert to numpy for StratifiedKFold (needs 1D labels)
        x_np = x_train_norm.numpy()
        y_np = y_train.numpy().flatten()

        from sklearn.model_selection import StratifiedKFold

        for param_idx, params in enumerate(param_grid, 1):
            fold_losses = []
            kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

            logger.info(f"\n[{param_idx}/{len(param_grid)}] Testing params: {params}")

            for fold_no, (train_idx, val_idx) in enumerate(kfold.split(x_np, y_np)):
                # Convert back to torch tensors
                x_train_fold = torch.from_numpy(x_np[train_idx]).float()
                y_train_fold = torch.from_numpy(y_np[train_idx]).float().reshape(-1, 1)
                x_val_fold = torch.from_numpy(x_np[val_idx]).float()
                y_val_fold = torch.from_numpy(y_np[val_idx]).float().reshape(-1, 1)

                # Create trainer with this config
                trainer = ModelTrain(
                    input_size=input_size,
                    hidden_size=params['hidden_size'],
                    batch_size=params['batch_size'],
                    n_epochs=params['n_epochs'],
                    learning_rate=params['learning_rate'],
                    optimizer=params['optimizer'],
                    criterion=criterion,
                    n_dataset=n)

                fold_loss = trainer.train(x_train_fold, y_train_fold, x_val_fold, y_val_fold, 
                                         early_stopping_patience=params.get('early_stopping_patience', 15),
                                         logger=logger, verbose=False)
                fold_losses.append(fold_loss)
                logger.info(f"  Fold {fold_no+1}/3, Val Loss: {fold_loss:.4f}")

            avg_loss = np.mean(fold_losses)
            logger.info(f"Average Val Loss: {avg_loss:.4f}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_params = params
                logger.info(f"  *** New best configuration! ***")

        logger.info(f"\n=== Best Params: {best_params} ===")
        logger.info(f"=== Best Avg Validation Loss: {best_loss:.4f} ===")

        logger.info(f'Hyperparameter tuning completed in {time.time()-start:.1f}s')

        # Retrain final model with best config
        logger.info("\n=== Training final model with best config on full train set ===")
        final_trainer = ModelTrain(
            input_size=input_size,
            hidden_size=best_params['hidden_size'],
            batch_size=best_params['batch_size'],
            n_epochs=best_params['n_epochs'],
            learning_rate=best_params['learning_rate'],
            optimizer=best_params['optimizer'],
            criterion=criterion,
            n_dataset=n
        )
        best_val_loss = final_trainer.train(x_train_norm, y_train, x_val_norm, y_val, 
                                            early_stopping_patience=best_params.get('early_stopping_patience', EARLY_STOPPING_PATIENCE),
                                            logger=logger, verbose=True)

        # Calculate validation accuracy for reporting
        final_trainer.model.eval()
        from torch.utils.data import TensorDataset, DataLoader
        val_dataset = TensorDataset(x_val_norm, y_val)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

        correct = 0
        total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                y_pred = final_trainer.model(x_batch)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        val_acc = correct / total

        logger.info(f'Final model - Val loss: {best_val_loss:.4f}, Val acc: {val_acc:.4f}')
        trainer = final_trainer

    else:
        logger.info("=== FIXED CONFIG MODE ===")
        # Adaptive configuration based on dataset
        hidden_multiplier = max(1, n // 10)
        config = {
            'input_size': input_size,
            'hidden_size': 128 * hidden_multiplier,  # Scale with dataset complexity
            'batch_size': 32,
            'n_epochs': 100,
            'learning_rate': 0.001,
            'optimizer': 'Adam'
        }
        logger.info(f"Using adaptive hidden_size: {config['hidden_size']} (n={n})")

        trainer = ModelTrain(
            config['input_size'],
            config['hidden_size'],
            config['batch_size'],
            config['n_epochs'],
            config['learning_rate'],
            config['optimizer'],
            criterion,
            n_dataset=n
        )
        start = time.time()
        best_val_loss = trainer.train(x_train_norm, y_train, x_val_norm, y_val, 
                                      early_stopping_patience=EARLY_STOPPING_PATIENCE,
                                      logger=logger, verbose=True)

        # Calculate validation accuracy
        trainer.model.eval()
        from torch.utils.data import TensorDataset, DataLoader
        val_dataset = TensorDataset(x_val_norm, y_val)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

        correct = 0
        total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                y_pred = trainer.model(x_batch)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        val_acc = correct / total

        logger.info(f'Finished training in {time.time()-start:.1f}s - Val loss: {best_val_loss:.4f}, Val acc: {val_acc:.4f}')

    # ========================================
    # EVALUATE ON TEST SET
    # ========================================
    logger.info("\n=== FINAL EVALUATION ON TEST SET ===")
    evaluator = ModelEvaluate(trainer.model, criterion)
    test_loss, test_acc = evaluator.evaluate(x_test_norm, y_test, batch_size=64)
    logger.info(f'Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}')

    # ========================================
    # SAVE MODEL
    # ========================================
    model_filename = f'models/NeuralNets/kryptonite_n{n}_acc{test_acc:.4f}_{timestamp}.pth'
    torch.save({
        'model_state_dict': trainer.model.state_dict(),
        'n_dataset': n,
        'input_size': input_size,
        'hidden_size': trainer.model.hidden_size,
        'test_accuracy': test_acc,
        'test_loss': test_loss,
        'best_params': best_params if USE_HYPERPARAMETER_TUNING else config,
        'timestamp': timestamp
    }, model_filename)
    logger.info(f"Model saved to: {model_filename}")

    # ========================================
    # SHOW SAMPLE PREDICTIONS (UNNORMALIZED)
    # ========================================
    x_min = x_train_norm.min(dim=0, keepdim=True).values  # for unnormalization
    x_max = x_train_norm.max(dim=0, keepdim=True).values

    logger.info("\n=== Sample Predictions (Unnormalized Inputs) ===")
    with torch.no_grad():
        n_show = min(SAMPLE_PREDICTIONS, x_test_norm.shape[0])
        sample_idx = torch.arange(n_show)
        sample_x_norm = x_test_norm[sample_idx]
        sample_x_unnorm = unnormalize(sample_x_norm, x_min, x_max)

        probs = trainer.model(sample_x_norm).numpy().flatten()  # Already includes sigmoid
        preds = (probs >= 0.5).astype(int)
        trues = y_test[sample_idx].numpy().flatten().astype(int)

    logger.info('Sample # | Input (unnormalized) | Prob | Pred | True')
    logger.info('-' * 80)
    for i, (xi, p, pr, t) in enumerate(zip(sample_x_unnorm.numpy(), probs, preds, trues)):
        xi_str = '[' + ','.join([f'{v:.2f}' for v in xi[:5]]) + ('...' if len(xi) > 5 else '') + ']'
        match = '✓' if pr == t else '✗'
        logger.info(f'{i+1:8} | {xi_str:30} | {p:.3f} | {pr:4} | {t:4} {match}')

    # Store trained model for this n
    trained_models[n] = trainer

    logger.info("\n" + "="*60)
    logger.info(f"=== COMPLETED n={n} ===")
    logger.info(f"Log saved to: {log_filename}")
    logger.info("="*60 + "\n")

    # Close handlers to avoid memory leaks
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

print("\n" + "="*60)
print("=== ALL DATASETS COMPLETED ===")
print(f"Logs saved in: logs/")
print(f"Models saved in: models/NeuralNets/")
print("="*60)

