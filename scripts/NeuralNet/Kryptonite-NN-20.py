import numpy as np
import torch
from sklearn.model_selection import train_test_split
import random
import logging
import time
from itertools import product
import os
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for cluster environments
import matplotlib.pyplot as plt

# ========================================
# SET RANDOM SEEDS FOR REPRODUCIBILITY
# ========================================
SEED = 42
random.seed(SEED)           # Python random module
np.random.seed(SEED)        # NumPy
torch.manual_seed(SEED)     # PyTorch CPU
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)  # For multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Setup logger for data loading
# Note: We'll create dataset-specific loggers later in the training loop
# This is just for initial data loading messages
data_logger = logging.getLogger('data_loading')
data_logger.setLevel(logging.INFO)
if not data_logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    data_logger.addHandler(console_handler)

data_logger.info(f"Random seeds set to {SEED} for reproducibility")

# ========================================
# DEVICE CONFIGURATION (GPU/CPU)
# ========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_logger.info(f"Using device: {device}")
if torch.cuda.is_available():
    data_logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    data_logger.info(f"CUDA Version: {torch.version.cuda}")

n_values = [20]

# Min-max normalization function
def minmax_normalize(tensor, minv, maxv, eps=1e-8):
    return (tensor - minv) / (maxv - minv + eps)

datasets = {}
for n in n_values:
    # Load dataset
    X = np.load(f'Datasets/kryptonite-{n}-X.npy')
    y = np.load(f'Datasets/kryptonite-{n}-y.npy')

    data_logger.info(f"\nLoaded dataset n={n}: X shape {X.shape}, y shape {y.shape}")
    
    # Check and handle NaN values in X 
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        col_means = np.nanmean(X, axis=0)
        nan_mask = np.isnan(X)
        X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    
    if np.isnan(y).any():
        valid_y = y[~np.isnan(y)]
        if len(valid_y) > 0:
            mode_value = np.bincount(valid_y.astype(int)).argmax()
            y[np.isnan(y)] = mode_value
    
    # Detailed class distribution analysis
    class_counts = np.bincount(y.astype(int))
    total_samples = len(y)
    data_logger.info(f"  Class distribution: {class_counts}")
    data_logger.info(f"    Class 0: {class_counts[0]} samples ({class_counts[0]/total_samples*100:.2f}%)")
    data_logger.info(f"    Class 1: {class_counts[1]} samples ({class_counts[1]/total_samples*100:.2f}%)")
    
    # Check for class imbalance
    imbalance_ratio = max(class_counts) / min(class_counts)
    if imbalance_ratio > 1.5:
        data_logger.warning(f"Class imbalance detected! Ratio: {imbalance_ratio:.2f}:1")
    else:
        data_logger.info(f"Classes are balanced (ratio: {imbalance_ratio:.2f}:1)")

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

    data_logger.info(f"  Dataset n={n}: Train={len(x_train_norm)}, Val={len(x_val_norm)}, Test={len(x_test_norm)}")
    
    # Log class distribution for each split
    train_class_counts = np.bincount(y_train.numpy().astype(int).flatten())
    val_class_counts = np.bincount(y_val.numpy().astype(int).flatten())
    test_class_counts = np.bincount(y_test.numpy().astype(int).flatten())
    
    data_logger.info(f"  Train split - Class 0: {train_class_counts[0]}, Class 1: {train_class_counts[1]} ({train_class_counts[1]/(train_class_counts[0]+train_class_counts[1])*100:.1f}% positive)")
    data_logger.info(f"  Val split   - Class 0: {val_class_counts[0]}, Class 1: {val_class_counts[1]} ({val_class_counts[1]/(val_class_counts[0]+val_class_counts[1])*100:.1f}% positive)")
    data_logger.info(f"  Test split  - Class 0: {test_class_counts[0]}, Class 1: {test_class_counts[1]} ({test_class_counts[1]/(test_class_counts[0]+test_class_counts[1])*100:.1f}% positive)")

import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader
import copy

class ResidualBlock(nn.Module):
    """Residual block with skip connection for better gradient flow"""
    def __init__(self, in_size, out_size, dropout_rate=0.3):
        super().__init__()
        self.fc = nn.Linear(in_size, out_size)
        self.bn = nn.BatchNorm1d(out_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        
        # Skip connection: project input to output size if needed
        self.skip = nn.Linear(in_size, out_size) if in_size != out_size else nn.Identity()
        
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.fc(x)
        if out.shape[0] > 1:
            out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Add skip connection
        out = out + identity
        return self.relu(out)

class KryptoniteNN(nn.Module):
    def __init__(self, input_size, hidden_size, n_dataset=10):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_dataset = n_dataset
        
        # For n=20, use much deeper and wider architecture with residual connections
        if n_dataset >= 20:
            # Ultra-deep network for hardest dataset
            self.input_layer = nn.Linear(input_size, hidden_size)
            self.input_bn = nn.BatchNorm1d(hidden_size)
            self.input_relu = nn.ReLU()
            self.input_dropout = nn.Dropout(0.3)
            
            # Stack of residual blocks for better gradient flow
            self.res_block1 = ResidualBlock(hidden_size, hidden_size, dropout_rate=0.3)
            self.res_block2 = ResidualBlock(hidden_size, hidden_size, dropout_rate=0.3)
            self.res_block3 = ResidualBlock(hidden_size, hidden_size // 2, dropout_rate=0.25)
            self.res_block4 = ResidualBlock(hidden_size // 2, hidden_size // 2, dropout_rate=0.25)
            self.res_block5 = ResidualBlock(hidden_size // 2, hidden_size // 4, dropout_rate=0.2)
            self.res_block6 = ResidualBlock(hidden_size // 4, hidden_size // 4, dropout_rate=0.2)
            
            self.output_layer = nn.Linear(hidden_size // 4, 1)
            # No sigmoid here - BCEWithLogitsLoss expects raw logits
            
        else:
            # Original architecture for easier datasets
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
            # No sigmoid here - BCEWithLogitsLoss expects raw logits
        
        # Apply proper weight initialization
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights using Kaiming initialization for ReLU networks"""
        if isinstance(module, nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            torch.nn.init.constant_(module.weight, 1)
            torch.nn.init.constant_(module.bias, 0)

    def forward(self, x):
        if self.n_dataset >= 20:
            # Deep residual pathway for n=20
            x = self.input_layer(x)
            if x.shape[0] > 1:
                x = self.input_bn(x)
            x = self.input_relu(x)
            x = self.input_dropout(x)
            
            x = self.res_block1(x)
            x = self.res_block2(x)
            x = self.res_block3(x)
            x = self.res_block4(x)
            x = self.res_block5(x)
            x = self.res_block6(x)
            
            x = self.output_layer(x)
            # Return raw logits (no sigmoid) for BCEWithLogitsLoss
        else:
            # Original forward for easier datasets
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
            # Return raw logits (no sigmoid) for BCEWithLogitsLoss
        
        return x

class ModelTrain:
    def __init__(self, input_size, hidden_size, batch_size, n_epochs, learning_rate, optimizer, criterion, n_dataset=10, device='cpu'):
        self.model = KryptoniteNN(input_size, hidden_size, n_dataset).to(device)
        self.device = device
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.criterion = criterion
        self.n_dataset = n_dataset
        
        # Track training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_acc': []
        }

        if optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)
        elif optimizer == "Adam":
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        elif optimizer == "AdamW":
            # AdamW is often better for deep networks
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Add learning rate scheduler for n=20 (reduces LR when plateauing)
        if n_dataset >= 20:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-7
            )
        else:
            self.scheduler = None

    def train(self, x_train, y_train, x_val, y_val, early_stopping_patience=15, logger=None, verbose=True, track_history=False):
        train_dataset = TensorDataset(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        val_dataset = TensorDataset(x_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)

        best_loss = float('inf')
        best_weights = copy.deepcopy(self.model.state_dict())
        patience_counter = 0
        
        # Log model size
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if logger and verbose:
            logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

        for epoch in range(self.n_epochs):
            self.model.train()
            epoch_loss = 0.0
            
            # Training
            for x_batch, y_batch in train_loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                
                # Add small noise for data augmentation (helps with generalization for n=20)
                if self.n_dataset >= 20 and self.model.training:
                    noise = torch.randn_like(x_batch) * 0.01
                    x_batch = x_batch + noise
                
                predicted = self.model(x_batch) 
                loss = self.criterion(predicted, y_batch)
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping for stability (especially important for deep networks)
                if self.n_dataset >= 20:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                epoch_loss += loss.item()

            # Validation
            self.model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                    y_pred_logits = self.model(x_batch)
                    val_loss += self.criterion(y_pred_logits, y_batch).item() * x_batch.size(0)
                    # Apply sigmoid to logits to get probabilities
                    y_pred = torch.sigmoid(y_pred_logits)
                    preds = (y_pred >= 0.5).float()
                    correct += (preds == y_batch).sum().item()
                    total += y_batch.size(0)
            
            val_loss /= total
            acc = correct / total
            
            # Update learning rate scheduler if using one
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
            
            # Track history if requested
            if track_history:
                self.history['train_loss'].append(epoch_loss / len(train_loader))
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(acc)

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

def params_tuning(param_grid, x_train, y_train, criterion, input_size, n_dataset=10, device='cpu'):
    """
    Hyperparameter tuning using StratifiedKFold cross-validation.
    
    Args:
        param_grid: list of dicts, each dict contains hyperparameters to try
        x_train: training features (torch tensor, normalized)
        y_train: training labels (torch tensor, shape [N, 1])
        criterion: loss function
        input_size: number of input features
        n_dataset: dataset number (10, 12, 14, 16, 18, 20) for adaptive architecture
        device: torch device (cpu or cuda)
    
    Returns:
        best_params: dict with best hyperparameters
    """
    best_loss = float('inf')
    best_params = None
    
    # Convert to numpy for StratifiedKFold (needs 1D labels)
    x_np = x_train.cpu().numpy()
    y_np = y_train.cpu().numpy().flatten()
    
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
                n_dataset=n_dataset,
                device=device)
            
            fold_loss = trainer.train(x_train_fold, y_train_fold, x_val_fold, y_val_fold, 
                                     early_stopping_patience=params.get('early_stopping_patience', 15),
                                     track_history=False)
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
    def __init__(self, model, criterion, device='cpu'):
        self.model = model
        self.criterion = criterion
        self.device = device

    def evaluate(self, x_test, y_test, batch_size=64):
        test_dataset = TensorDataset(x_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                y_pred_logits = self.model(x_batch)
                total_loss += self.criterion(y_pred_logits, y_batch).item() * x_batch.size(0)
                # Apply sigmoid to logits to get probabilities
                y_pred = torch.sigmoid(y_pred_logits)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        
        avg_loss = total_loss / total
        acc = correct / total
        return avg_loss, acc

# ========================================
# USER SETTINGS
# ========================================
USE_HYPERPARAMETER_TUNING = True
EARLY_STOPPING_PATIENCE = 20

# Option to test proven config first before full grid search
TEST_PROVEN_CONFIG_FIRST = True  # Set to False to skip baseline test

# Get absolute path to current working directory (works on clusters)
BASE_DIR = os.path.abspath(os.getcwd())
LOGS_DIR = os.path.join(BASE_DIR, 'logs')
MODELS_DIR = os.path.join(BASE_DIR, 'models/NeuralNets')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')

# Create directories with exist_ok=True (safe for parallel jobs)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print(f"Output directories:")
print(f"  Logs:   {LOGS_DIR}")
print(f"  Models: {MODELS_DIR}")
print(f"  Plots:  {PLOTS_DIR}")

trained_models = {}  # to store trainer/model per n
training_histories = {}  # to store training curves

for n in n_values:
    # ========================================
    # SETUP LOGGING FOR THIS DATASET
    # ========================================
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(LOGS_DIR, f'kryptonite_n{n}_{timestamp}.log')
    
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
    
    # Check class distribution (for logging only, no automatic weighting)
    train_classes = y_train.numpy().flatten()
    class_counts = np.bincount(train_classes.astype(int))
    total_samples = len(train_classes)
    
    logger.info(f"Class distribution analysis:")
    logger.info(f"  Class 0: {class_counts[0]} samples ({class_counts[0]/total_samples*100:.2f}%)")
    logger.info(f"  Class 1: {class_counts[1]} samples ({class_counts[1]/total_samples*100:.2f}%)")
    logger.info(f"  Imbalance ratio: {max(class_counts)/min(class_counts):.3f}:1")
    
    # Use standard BCEWithLogitsLoss without class weighting
    criterion = nn.BCEWithLogitsLoss().to(device)
    logger.info(f"Using BCEWithLogitsLoss WITHOUT automatic class weighting")
    
    logger.info(f"Dataset n={n} loaded")
    logger.info(f"Input size: {input_size}")
    logger.info(f"Train samples: {len(x_train_norm)}, Val: {len(x_val_norm)}, Test: {len(x_test_norm)}")
    
    # Log current split's class distribution
    val_classes = y_val.numpy().flatten()
    logger.info(f"Training set class balance: Class 0={np.sum(train_classes==0)}, Class 1={np.sum(train_classes==1)}")
    logger.info(f"Validation set class balance: Class 0={np.sum(val_classes==0)}, Class 1={np.sum(val_classes==1)}")

    # ========================================
    # HYPERPARAMETER TUNING OR FIXED CONFIG
    # ========================================
    if USE_HYPERPARAMETER_TUNING:
        logger.info("=== HYPERPARAMETER TUNING MODE ===")
        
        # Test proven configuration first as baseline
        if TEST_PROVEN_CONFIG_FIRST:
            logger.info("\n=== Testing Proven Config from Previous Run (Baseline) ===")
            proven_config = {
                'n_epochs': 600,  # Extended from 200
                'batch_size': 32,
                'learning_rate': 0.001,
                'hidden_size': 2048,  # Scaled up from 1024
                'optimizer': 'Adam',
                'early_stopping_patience': 100
            }
            logger.info(f"Proven config: {proven_config}")
            
            # Quick 3-fold CV test
            fold_losses = []
            x_np = x_train_norm.cpu().numpy()
            y_np = y_train.cpu().numpy().flatten()
            kfold = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            
            for fold_no, (train_idx, val_idx) in enumerate(kfold.split(x_np, y_np)):
                x_train_fold = torch.from_numpy(x_np[train_idx]).float()
                y_train_fold = torch.from_numpy(y_np[train_idx]).float().reshape(-1, 1)
                x_val_fold = torch.from_numpy(x_np[val_idx]).float()
                y_val_fold = torch.from_numpy(y_np[val_idx]).float().reshape(-1, 1)
                
                trainer = ModelTrain(
                    input_size=input_size,
                    hidden_size=proven_config['hidden_size'],
                    batch_size=proven_config['batch_size'],
                    n_epochs=proven_config['n_epochs'],
                    learning_rate=proven_config['learning_rate'],
                    optimizer=proven_config['optimizer'],
                    criterion=criterion,
                    n_dataset=n,
                    device=device)
                
                fold_loss = trainer.train(x_train_fold, y_train_fold, x_val_fold, y_val_fold,
                                         early_stopping_patience=proven_config['early_stopping_patience'],
                                         logger=logger, verbose=False)
                fold_losses.append(fold_loss)
                logger.info(f"  Baseline Fold {fold_no+1}/3, Val Loss: {fold_loss:.4f}")
                
                if device.type == 'cuda':
                    del trainer
                    torch.cuda.empty_cache()
            
            baseline_loss = np.mean(fold_losses)
            logger.info(f"Baseline Average Val Loss: {baseline_loss:.4f}")
            logger.info("This is your target to beat with new configs!\n")

        # Define hyperparameter grid
        if n >= 20:
            base_hidden_sizes = [2048, 3072, 4096]  # Test larger + proven size range
            base_epochs = [600]  # Single epoch count
            base_patience = [100]  # Single patience value
            base_lr = [0.001, 0.0005, 0.0001]  # Include proven 0.001 + smaller values
        
        param_grid_dict = {
            'n_epochs': base_epochs,
            'batch_size': [32, 64],  # Include proven batch_size=32
            'learning_rate': base_lr,
            'hidden_size': base_hidden_sizes,
            'optimizer': ['Adam', 'AdamW'],  # Include proven Adam + try AdamW
            'early_stopping_patience': base_patience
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
        x_np = x_train_norm.cpu().numpy()
        y_np = y_train.cpu().numpy().flatten()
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
                    n_dataset=n,
                    device=device)
                
                fold_loss = trainer.train(x_train_fold, y_train_fold, x_val_fold, y_val_fold, 
                                         early_stopping_patience=params.get('early_stopping_patience', 15),
                                         logger=logger, verbose=False)
                fold_losses.append(fold_loss)
                logger.info(f"  Fold {fold_no+1}/3, Val Loss: {fold_loss:.4f}")
                
                # Clear GPU memory after each fold to prevent OOM
                if device.type == 'cuda':
                    del trainer
                    torch.cuda.empty_cache()
            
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
            n_dataset=n,
            device=device
        )
        best_val_loss = final_trainer.train(x_train_norm, y_train, x_val_norm, y_val, 
                                            early_stopping_patience=best_params.get('early_stopping_patience', EARLY_STOPPING_PATIENCE),
                                            logger=logger, verbose=True, track_history=True)
        
        # Calculate validation accuracy for reporting
        final_trainer.model.eval()
        val_dataset = TensorDataset(x_val_norm, y_val)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        correct = 0
        total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                y_pred_logits = final_trainer.model(x_batch)
                y_pred = torch.sigmoid(y_pred_logits)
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
            n_dataset=n,
            device=device
        )
        start = time.time()
        best_val_loss = trainer.train(x_train_norm, y_train, x_val_norm, y_val, 
                                      early_stopping_patience=EARLY_STOPPING_PATIENCE,
                                      logger=logger, verbose=True, track_history=True)
        
        # Calculate validation accuracy
        trainer.model.eval()
        val_dataset = TensorDataset(x_val_norm, y_val)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        correct = 0
        total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                y_pred_logits = trainer.model(x_batch)
                y_pred = torch.sigmoid(y_pred_logits)
                preds = (y_pred >= 0.5).float()
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
        val_acc = correct / total

    # ========================================
    # EVALUATE ON TEST SET
    # ========================================
    logger.info("\n=== FINAL EVALUATION ON TEST SET ===")
    evaluator = ModelEvaluate(trainer.model, criterion, device=device)
    test_loss, test_acc = evaluator.evaluate(x_test_norm, y_test, batch_size=64)
    logger.info(f'Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}')

    # ========================================
    # SAVE MODEL
    # ========================================
    model_filename = os.path.join(MODELS_DIR, f'kryptonite_n{n}_acc{test_acc:.4f}_{timestamp}.pth')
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

    # Skip sample predictions (user disabled)
    logger.info("Skipping sample predictions (disabled by user)")

    # Store trained model for this n
    trained_models[n] = trainer
    training_histories[n] = trainer.history
    
    # Close and remove handlers for this dataset
    logger.info(f"Log saved to: {log_filename}")
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

# Final summary after all datasets
print("\n" + "="*60)
print("=== ALL DATASETS COMPLETED ===")
print(f"Models saved in: {MODELS_DIR}")
print(f"Logs saved in:   {LOGS_DIR}")
print(f"Plots saved in:  {PLOTS_DIR}")
print("="*60)

# ========================================
# PLOT TRAINING CURVES
# ========================================
print("\nGenerating training curve plots...")

# Create figure with subplots for loss and accuracy
fig, axes = plt.subplots(2, 1, figsize=(12, 10))
fig.suptitle('Training Curves: Best Model per Dataset', fontsize=16, fontweight='bold')

# Plot 1: Validation Loss vs Epochs
ax1 = axes[0]
for n in sorted(training_histories.keys()):
    history = training_histories[n]
    epochs = range(1, len(history['val_loss']) + 1)
    ax1.plot(epochs, history['val_loss'], marker='o', markersize=3, 
             label=f'n={n}', linewidth=2, alpha=0.8)

ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Validation Loss', fontsize=12)
ax1.set_title('Validation Loss vs Epoch (Best Hyperparameters)', fontsize=14)
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(left=1)

# Plot 2: Validation Accuracy vs Epochs
ax2 = axes[1]
for n in sorted(training_histories.keys()):
    history = training_histories[n]
    epochs = range(1, len(history['val_acc']) + 1)
    ax2.plot(epochs, history['val_acc'], marker='o', markersize=3,
             label=f'n={n}', linewidth=2, alpha=0.8)

ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Validation Accuracy', fontsize=12)
ax2.set_title('Validation Accuracy vs Epoch (Best Hyperparameters)', fontsize=14)
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(left=1)
ax2.set_ylim([0, 1])

plt.tight_layout()

# Save plot with absolute path
plot_filename = os.path.join(PLOTS_DIR, 'training_curves_all_datasets.png')
plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
print(f"Saved training curves to: {plot_filename}")

plt.show()

# ========================================
# INDIVIDUAL PLOTS PER DATASET
# ========================================
for n in sorted(training_histories.keys()):
    history = training_histories[n]
    epochs = range(1, len(history['val_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Training Curves for Dataset n={n}', fontsize=14, fontweight='bold')
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2, alpha=0.7)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2, alpha=0.7)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Loss vs Epoch', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, history['val_acc'], 'g-', label='Val Accuracy', linewidth=2, alpha=0.7)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Accuracy', fontsize=11)
    ax2.set_title('Validation Accuracy vs Epoch', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    # Add final metrics as text
    final_acc = history['val_acc'][-1]
    final_loss = history['val_loss'][-1]
    ax2.text(0.02, 0.98, f'Final Acc: {final_acc:.4f}\nFinal Loss: {final_loss:.4f}',
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save individual plot with absolute path
    plot_filename = os.path.join(PLOTS_DIR, f'training_curve_n{n}.png')
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Saved n={n} plot to: {plot_filename}")
    
    plt.show()

print("\n✓ All training curve plots generated successfully!")
