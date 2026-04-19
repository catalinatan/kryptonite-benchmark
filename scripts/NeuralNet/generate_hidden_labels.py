#!/usr/bin/env python3
"""
generate_hidden_labels.py

Load trained checkpoints from `models/`, choose the best checkpoint per dataset (n),
run inference on the corresponding `Datasets/hidden-kryptonite-{n}-X.npy`, and
save binary predicted labels as `hiddenlabels/y_predicted_{n}.npy` (shape: [N,], dtype=int).

Usage:
  python generate_hidden_labels.py --models-dir models --data-dir Datasets --out-dir hiddenlabels --device cpu

The script selects the best checkpoint per `n_dataset` using the saved checkpoint key
`test_accuracy` when present; otherwise it falls back to file modification time.
"""
import os
import re
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import logging


class ResidualBlock(nn.Module):
    def __init__(self, in_size, out_size, dropout_rate=0.3):
        super().__init__()
        self.fc = nn.Linear(in_size, out_size)
        self.bn = nn.BatchNorm1d(out_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.skip = nn.Linear(in_size, out_size) if in_size != out_size else nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.fc(x)
        if out.shape[0] > 1:
            out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = out + identity
        return self.relu(out)


class KryptoniteNN(nn.Module):
    """Model architecture matching the training code (supports n_dataset >=20 deep branch).
    Only the parts needed for inference are implemented here.
    """
    def __init__(self, input_size, hidden_size, n_dataset=10):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_dataset = n_dataset

        if n_dataset >= 20:
            self.input_layer = nn.Linear(input_size, hidden_size)
            self.input_bn = nn.BatchNorm1d(hidden_size)
            self.input_relu = nn.ReLU()
            self.input_dropout = nn.Dropout(0.3)

            self.res_block1 = ResidualBlock(hidden_size, hidden_size, dropout_rate=0.3)
            self.res_block2 = ResidualBlock(hidden_size, hidden_size, dropout_rate=0.3)
            self.res_block3 = ResidualBlock(hidden_size, hidden_size // 2, dropout_rate=0.25)
            self.res_block4 = ResidualBlock(hidden_size // 2, hidden_size // 2, dropout_rate=0.25)
            self.res_block5 = ResidualBlock(hidden_size // 2, hidden_size // 4, dropout_rate=0.2)
            self.res_block6 = ResidualBlock(hidden_size // 4, hidden_size // 4, dropout_rate=0.2)

            self.output_layer = nn.Linear(hidden_size // 4, 1)
        else:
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

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            torch.nn.init.constant_(module.weight, 1)
            torch.nn.init.constant_(module.bias, 0)

    def forward(self, x):
        if self.n_dataset >= 20:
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
        else:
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

        return x


def find_model_for_n(models_dir, n):
    """Return the single model path in `models_dir` that matches dataset n.

    This function is intentionally strict: it requires exactly one matching `.pth`
    filename containing `n{n}`. If none or multiple are found it raises an error.
    No fallback behavior is implemented — the repository is expected to contain
    the correct single checkpoint per dataset.
    """
    files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
    matches = [os.path.join(models_dir, f) for f in files if re.search(rf'n{n}\b|n{n}_|n{n}\.', f)]

    if len(matches) == 0:
        raise FileNotFoundError(f"No checkpoint found in '{models_dir}' for n={n}. Expected a .pth file containing 'n{n}' in its name.")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple checkpoints found for n={n}: {matches}. Please keep a single .pth per dataset.")

    return matches[0]


def infer_and_save(model_path, data_path, out_path, device='cpu', batch_size=1024, threshold=0.5):
    logger = logging.getLogger('generate_hidden_labels')
    logger.info(f"Loading checkpoint: {model_path}")
    ckpt = torch.load(model_path, map_location='cpu')

    input_size = ckpt.get('input_size')
    hidden_size = ckpt.get('hidden_size')
    n_dataset = ckpt.get('n_dataset', 10)

    if input_size is None or hidden_size is None:
        raise RuntimeError(f"Checkpoint {model_path} lacks 'input_size' or 'hidden_size' metadata")

    device = torch.device(device)
    model = KryptoniteNN(input_size=input_size, hidden_size=hidden_size, n_dataset=n_dataset)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()

    X = np.load(data_path)
    N, D = X.shape
    if D != input_size:
        raise RuntimeError(f"Feature dimension mismatch for {data_path}: model expects {input_size}, data has {D}")

    x_tensor = torch.from_numpy(X.astype(np.float32))
    dataset = TensorDataset(x_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    preds = []
    with torch.no_grad():
        for batch in loader:
            xb = batch[0].to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)
            batch_preds = (probs >= threshold).astype(np.int8)
            preds.append(batch_preds)

    y_pred = np.concatenate(preds, axis=0)

    # Ensure length matches original
    if y_pred.shape[0] != N:
        raise RuntimeError(f"Prediction length {y_pred.shape[0]} doesn't match input length {N}")

    # Save
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, y_pred)
    logger.info(f"Saved predictions to: {out_path} (shape: {y_pred.shape}, dtype: {y_pred.dtype})")
    # Free GPU memory if used
    if device != 'cpu':
        try:
            del model
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(models_dir, data_dir, out_dir, device, batch_size):
    # Find all hidden dataset files and run each with its matching single .pth model
    hidden_files = [f for f in os.listdir(data_dir) if re.match(r'hidden-kryptonite-(\d+)-X\.npy$', f)]
    if not hidden_files:
        logger = logging.getLogger('generate_hidden_labels')
        logger.error(f"No hidden datasets found in {data_dir}")
        return

    for fname in sorted(hidden_files):
        m = re.match(r'hidden-kryptonite-(\d+)-X\.npy$', fname)
        if not m:
            continue
        n = int(m.group(1))
        data_path = os.path.join(data_dir, fname)

        try:
            ckpt_path = find_model_for_n(models_dir, n)
        except Exception as e:
            logger = logging.getLogger('generate_hidden_labels')
            logger.error(f"ERROR: {e}")
            raise

        out_fname = f'y_predicted_{n}.npy'
        out_path = os.path.join(out_dir, out_fname)

        try:
            logger = logging.getLogger('generate_hidden_labels')
            logger.info(f"using {os.path.basename(ckpt_path)} on {os.path.basename(data_path)} hidden dataset file")
            infer_and_save(ckpt_path, data_path, out_path, device=device, batch_size=batch_size)
        except Exception as e:
            logger = logging.getLogger('generate_hidden_labels')
            logger.error(f"Failed for n={n} with checkpoint {ckpt_path}: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate hidden labels using trained models')
    parser.add_argument('--models-dir', default='models/NeuralNets', help='Directory with model .pth files')
    parser.add_argument('--data-dir', default='Datasets', help='Directory with hidden dataset .npy files')
    parser.add_argument('--out-dir', default='hiddenlabels', help='Output directory for predicted .npy files')
    parser.add_argument('--device', default='cpu', help='Device to run inference on (cpu or cuda)')
    parser.add_argument('--batch-size', default=1024, type=int, help='Batch size for inference')
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    main(args.models_dir, args.data_dir, args.out_dir, args.device, args.batch_size)
