#!/usr/bin/env python3
"""Parse training logs and generate plots for validation loss/accuracy vs epoch.

Saves:
 - plots/val_loss_all.png
 - plots/val_acc_all.png
 - plots/training_curve_<logbasename>.png (per-log)

Usage: run from repo root: `python3 scripts/plot_logs.py`
"""
import os
import re
import glob
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LOGS_DIR = os.path.join(BASE_DIR, 'logs')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

epoch_re = re.compile(r"Epoch\s+(\d+)(?:/\d+)?[^\n]*Val Loss:\s*([0-9]*\.?[0-9]+),\s*Val Acc:\s*([0-9]*\.?[0-9]+)")
train_loss_re = re.compile(r"Train Loss:\s*([0-9]*\.?[0-9]+)")

def parse_log(path):
    epochs = []
    val_losses = []
    val_accs = []
    train_losses = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            m = epoch_re.search(line)
            if m:
                epoch = int(m.group(1))
                val_loss = float(m.group(2))
                val_acc = float(m.group(3))
                epochs.append(epoch)
                val_losses.append(val_loss)
                val_accs.append(val_acc)
                continue

            # fallback: try to capture occasional training-loss lines
            mt = train_loss_re.search(line)
            if mt:
                try:
                    train_losses.append(float(mt.group(1)))
                except Exception:
                    pass

    # If train_losses length equals val_losses length, align; else leave train_losses empty
    if len(train_losses) != len(val_losses):
        train_losses = []

    return {
        'epochs': epochs,
        'val_loss': val_losses,
        'val_acc': val_accs,
        'train_loss': train_losses
    }

def make_combined_plots(all_histories):
    # Validation Loss combined
    plt.figure(figsize=(10, 6))
    for name, h in sorted(all_histories.items()):
        if not h['val_loss']:
            continue
        epochs = list(range(1, len(h['val_loss'])+1)) if not h['epochs'] else h['epochs']
        plt.plot(epochs, h['val_loss'], marker='o', linewidth=1.5, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title('Validation Loss vs Epoch (all runs)')
    plt.grid(alpha=0.3)
    plt.legend(loc='best')
    out1 = os.path.join(PLOTS_DIR, 'val_loss_all.png')
    plt.tight_layout()
    plt.savefig(out1, dpi=150)
    plt.close()

    # Validation Accuracy combined
    plt.figure(figsize=(10, 6))
    for name, h in sorted(all_histories.items()):
        if not h['val_acc']:
            continue
        epochs = list(range(1, len(h['val_acc'])+1)) if not h['epochs'] else h['epochs']
        plt.plot(epochs, h['val_acc'], marker='o', linewidth=1.5, label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy vs Epoch (all runs)')
    plt.grid(alpha=0.3)
    plt.ylim(0.0, 1.0)
    plt.legend(loc='best')
    out2 = os.path.join(PLOTS_DIR, 'val_acc_all.png')
    plt.tight_layout()
    plt.savefig(out2, dpi=150)
    plt.close()

    return out1, out2

def make_individual_plots(name, h):
    if not (h['val_loss'] or h['train_loss'] or h['val_acc']):
        return None

    epochs = list(range(1, len(h['val_loss'])+1)) if not h['epochs'] else h['epochs']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Training Curves for {name}', fontsize=14)

    # Loss subplot
    if h['train_loss']:
        axes[0].plot(epochs, h['train_loss'], label='Train Loss', color='tab:blue')
    if h['val_loss']:
        axes[0].plot(epochs, h['val_loss'], label='Val Loss', color='tab:red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy subplot
    if h['val_acc']:
        axes[1].plot(epochs, h['val_acc'], label='Val Acc', color='tab:green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    out = os.path.join(PLOTS_DIR, f'training_curve_{name}.png')
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out

def summarize_final_metrics(all_histories):
    summary = []
    for name, h in sorted(all_histories.items()):
        if not h['val_loss']:
            continue
        final_epoch = h['epochs'][-1] if h['epochs'] else len(h['val_loss'])
        final_val_loss = h['val_loss'][-1]
        final_val_acc = h['val_acc'][-1] if h['val_acc'] else float('nan')
        summary.append((name, final_epoch, final_val_loss, final_val_acc))
    return summary

def main():
    log_files = sorted(glob.glob(os.path.join(LOGS_DIR, '*.log')))
    if not log_files:
        print('No log files found in', LOGS_DIR)
        return

    all_histories = {}
    for p in log_files:
        name = os.path.splitext(os.path.basename(p))[0]
        h = parse_log(p)
        all_histories[name] = h
        print(f'Parsed {name}: epochs={len(h["val_loss"])}, has_train_loss={len(h["train_loss"])>0}')

    out_combined = make_combined_plots(all_histories)
    print('Saved combined plots:', out_combined)

    generated = []
    for name, h in all_histories.items():
        out = make_individual_plots(name, h)
        if out:
            generated.append(out)
            print('Saved individual plot for', name, '->', out)
        else:
            print('No epoch-level data to plot for', name)

    summary = summarize_final_metrics(all_histories)
    if summary:
        print('\nFinal metrics summary:')
        for row in summary:
            print(f'  {row[0]}: epoch={row[1]}, val_loss={row[2]:.4f}, val_acc={row[3]:.4f}')

    print('\nAll done. Plots saved to', PLOTS_DIR)

if __name__ == '__main__':
    main()
