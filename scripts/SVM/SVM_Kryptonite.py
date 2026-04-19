import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import warnings
import json
import os
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_context("notebook", font_scale=1.2)
sns.set_palette("husl")

def load_and_preprocess_data(n, random_state=42, test_size_total=0.4):
    """
    Load Kryptonite-n dataset and preprocess for SVM.

    Args:
        n: Dataset dimension (10, 12, 14, 16, 18, or 20)
        random_state: Random seed for reproducibility
        test_size_total: Proportion of data for validation + test (default 0.4)

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test, scaler)

    Mathematical Note:
        Feature standardization is CRITICAL for SVMs because:
        1. SVM optimization is sensitive to feature scales (affects ||w||^2 term)
        2. RBF kernel uses Euclidean distance, which is scale-dependent
        3. Standardization: z = (x - μ) / σ ensures all features contribute equally
    """
    # Load data
    X = np.load(f'Datasets/kryptonite-{n}-X.npy')
    y = np.load(f'Datasets/kryptonite-{n}-y.npy')

    print(f"Loaded Kryptonite-{n} dataset: X shape = {X.shape}, y shape = {y.shape}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")

    # Split into train (60%), validation (20%), test (20%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size_total, random_state=random_state, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )

    # Standardize features: fit scaler on training data only to avoid data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"Train: {X_train_scaled.shape}, Val: {X_val_scaled.shape}, Test: {X_test_scaled.shape}")
    print(f"Feature means after scaling (should be ~0): {X_train_scaled.mean(axis=0)[:3]}")
    print(f"Feature stds after scaling (should be ~1): {X_train_scaled.std(axis=0)[:3]}")
    print("-" * 70)

    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler

def train_linear_svm(X_train, y_train, X_val, y_val, C_values=None):
    """
    Train Linear SVM with hyperparameter tuning over C parameter.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data for hyperparameter selection
        C_values: List of C values to try (regularization strength)

    Returns:
        best_model: Trained LinearSVC with best C value
        best_C: Best regularization parameter
        val_accuracy: Validation accuracy

    Mathematical Note:
        - Small C: More regularization, wider margin, more misclassifications allowed
        - Large C: Less regularization, narrower margin, fewer misclassifications
        - C trades off ||w||^2 (margin) vs Σξ_i (training error)
    """
    if C_values is None:
        # Try a range of C values from weak to strong regularization
        C_values = [0.001, 0.01, 0.1, 1, 10, 100]

    best_accuracy = 0
    best_C = None
    best_model = None

    print("Tuning Linear SVM hyperparameter C...")
    for C in C_values:
        # LinearSVC uses squared hinge loss for efficiency
        # dual=False is faster when n_samples > n_features
        model = LinearSVC(C=C, max_iter=10000, random_state=42, dual='auto')
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_val_pred = model.predict(X_val)
        val_acc = accuracy_score(y_val, y_val_pred)

        print(f"  C={C:7.3f} -> Val Accuracy: {val_acc:.4f}")

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_C = C
            best_model = model

    print(f"\nBest C: {best_C}, Best Val Accuracy: {best_accuracy:.4f}")
    return best_model, best_C, best_accuracy

def train_rbf_svm(X_train, y_train, X_val, y_val, C_values=None, gamma_values=None):
    """
    Train RBF kernel SVM with grid search over C and gamma.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        C_values: List of C values (regularization)
        gamma_values: List of gamma values (kernel width)

    Returns:
        best_model: Trained SVC with best hyperparameters
        best_params: Dictionary with best C and gamma
        val_accuracy: Best validation accuracy

    Mathematical Note:
        RBF kernel K(x,x') = exp(-γ||x-x'||²) creates infinite-dimensional feature space.
        - γ = 1/(n_features * X.var()) is a good default (scikit-learn's 'scale')
        - We search both C (margin/error trade-off) and γ (kernel complexity)
    """
    if C_values is None:
        # Broad search for C
        C_values = [0.1, 1, 10, 100, 1000]

    if gamma_values is None:
        # Gamma values: 'scale' means 1/(n_features * variance)
        # Also try smaller and larger values
        gamma_values = ['scale', 0.001, 0.01, 0.1, 1]

    best_accuracy = 0
    best_params = {}
    best_model = None

    print("Grid Search for RBF SVM (C, gamma)...")
    print(f"Testing {len(C_values)} C values × {len(gamma_values)} gamma values = {len(C_values)*len(gamma_values)} combinations")
    print()

    for C in C_values:
        for gamma in gamma_values:
            # Train SVM with RBF kernel
            model = SVC(kernel='rbf', C=C, gamma=gamma, random_state=42)
            model.fit(X_train, y_train)

            # Evaluate on validation set
            y_val_pred = model.predict(X_val)
            val_acc = accuracy_score(y_val, y_val_pred)

            print(f"  C={C:7.1f}, gamma={str(gamma):8s} -> Val Acc: {val_acc:.4f}, Support Vectors: {model.n_support_.sum()}")

            if val_acc > best_accuracy:
                best_accuracy = val_acc
                best_params = {'C': C, 'gamma': gamma}
                best_model = model

    print(f"\nBest Parameters: C={best_params['C']}, gamma={best_params['gamma']}")
    print(f"Best Val Accuracy: {best_accuracy:.4f}")
    print(f"Number of Support Vectors: {best_model.n_support_.sum()} / {len(X_train)}")

    return best_model, best_params, best_accuracy

n_values = [10, 12, 14, 16, 18, 20]
target_accuracies = {10: 0.94, 12: 0.93, 14: 0.92, 16: 0.91, 18: 0.80, 20: 0.75}

# Storage for results
results = {
    'n': [],
    'linear_test_acc': [],
    'rbf_test_acc': [],
    'target_acc': [],
    'linear_best_C': [],
    'rbf_best_C': [],
    'rbf_best_gamma': [],
    'rbf_n_support_vectors': []
}

print("=" * 80)
print("COMPREHENSIVE EVALUATION: TRAINING ON ALL KRYPTONITE DATASETS")
print("=" * 80)

for n in n_values:
    print(f"\n{'='*80}")
    print(f"DATASET: Kryptonite-{n}")
    print(f"Target Accuracy: {target_accuracies[n]:.2%}")
    print(f"{'='*80}\n")

    # Load and preprocess data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = load_and_preprocess_data(n)

    # Train Linear SVM
    print("\n--- Linear SVM ---")
    linear_model, best_C_lin, _ = train_linear_svm(X_train, y_train, X_val, y_val)
    y_test_pred_lin = linear_model.predict(X_test)
    linear_acc = accuracy_score(y_test, y_test_pred_lin)

    # Train RBF SVM
    print("\n--- RBF Kernel SVM ---")
    rbf_model, best_params_rbf, _ = train_rbf_svm(X_train, y_train, X_val, y_val)
    y_test_pred_rbf = rbf_model.predict(X_test)
    rbf_acc = accuracy_score(y_test, y_test_pred_rbf)

    # Store results
    results['n'].append(n)
    results['linear_test_acc'].append(linear_acc)
    results['rbf_test_acc'].append(rbf_acc)
    results['target_acc'].append(target_accuracies[n])
    results['linear_best_C'].append(best_C_lin)
    results['rbf_best_C'].append(best_params_rbf['C'])
    results['rbf_best_gamma'].append(best_params_rbf['gamma'])
    results['rbf_n_support_vectors'].append(rbf_model.n_support_.sum())

    # Print summary
    print(f"\n{'='*80}")
    print(f"RESULTS SUMMARY FOR n={n}")
    print(f"{'='*80}")
    print(f"Linear SVM:  {linear_acc:.4f} (C={best_C_lin})")
    print(f"RBF SVM:     {rbf_acc:.4f} (C={best_params_rbf['C']}, γ={best_params_rbf['gamma']})")
    print(f"Target:      {target_accuracies[n]:.4f}")
    print(f"Gap (RBF):   {target_accuracies[n] - rbf_acc:+.4f}")

    # Check if target met
    if rbf_acc >= target_accuracies[n]:
        print(f"TARGET MET! RBF SVM exceeds the {target_accuracies[n]:.2%} threshold")
    else:
        print(f"Target not met (need {(target_accuracies[n] - rbf_acc):.4f} more)")
    print(f"{'='*80}\n")

print("\n" + "=" * 80)
print("EVALUATION COMPLETE!")
print("=" * 80)


# Create comprehensive results visualization
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Accuracy Comparison
ax1 = axes[0, 0]
x_pos = np.arange(len(results['n']))
width = 0.25

bars1 = ax1.bar(x_pos - width, results['linear_test_acc'], width, label='Linear SVM', alpha=0.8, color='steelblue')
bars2 = ax1.bar(x_pos, results['rbf_test_acc'], width, label='RBF SVM', alpha=0.8, color='darkorange')
bars3 = ax1.bar(x_pos + width, results['target_acc'], width, label='Target', alpha=0.8, color='forestgreen')

ax1.set_xlabel('Dataset Dimension (n)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
ax1.set_title('SVM Performance vs Target Accuracy', fontsize=14, fontweight='bold')
ax1.set_xticks(x_pos)
ax1.set_xticklabels([f'n={n}' for n in results['n']])
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim([0.4, 1.0])

# Add value labels on bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)

# Plot 2: Improvement of RBF over Linear
ax2 = axes[0, 1]
improvement = [rbf - lin for rbf, lin in zip(results['rbf_test_acc'], results['linear_test_acc'])]
colors = ['green' if imp > 0 else 'red' for imp in improvement]
bars = ax2.bar(results['n'], improvement, color=colors, alpha=0.7, edgecolor='black')
ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax2.set_xlabel('Dataset Dimension (n)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Accuracy Improvement', fontsize=12, fontweight='bold')
ax2.set_title('RBF SVM Improvement Over Linear SVM', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:+.3f}', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)

# Plot 3: Gap from Target (RBF SVM)
ax3 = axes[1, 0]
gaps = [target - rbf for target, rbf in zip(results['target_acc'], results['rbf_test_acc'])]
colors = ['green' if gap <= 0 else 'red' for gap in gaps]
bars = ax3.bar(results['n'], gaps, color=colors, alpha=0.7, edgecolor='black')
ax3.axhline(y=0, color='black', linestyle='-', linewidth=2)
ax3.set_xlabel('Dataset Dimension (n)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Gap from Target', fontsize=12, fontweight='bold')
ax3.set_title('RBF SVM: Distance from Target Accuracy\n(Negative = Target Met)', fontsize=14, fontweight='bold')
ax3.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels and status
for i, bar in enumerate(bars):
    height = bar.get_height()
    status = "✓ Met" if height <= 0 else "✗ Miss"
    ax3.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:+.3f}\n{status}', ha='center', 
            va='bottom' if height > 0 else 'top', fontsize=9, fontweight='bold')

# Plot 4: Number of Support Vectors
ax4 = axes[1, 1]
ax4.plot(results['n'], results['rbf_n_support_vectors'], marker='o', markersize=10, 
         linewidth=2, color='purple', label='Support Vectors')
ax4.set_xlabel('Dataset Dimension (n)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Number of Support Vectors', fontsize=12, fontweight='bold')
ax4.set_title('RBF SVM: Support Vectors vs Dimension', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, linestyle='--')
ax4.legend(fontsize=11)

# Add value labels
for x, y in zip(results['n'], results['rbf_n_support_vectors']):
    ax4.text(x, y, f'{y}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('plots/svm_kryptonite_results.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as '../../plots/svm_kryptonite_results.png'")
plt.show()

import pandas as pd

summary_df = pd.DataFrame({
    'n': results['n'],
    'Linear SVM': [f"{acc:.4f}" for acc in results['linear_test_acc']],
    'RBF SVM': [f"{acc:.4f}" for acc in results['rbf_test_acc']],
    'Target': [f"{acc:.4f}" for acc in results['target_acc']],
    'Gap': [f"{target - rbf:+.4f}" for target, rbf in zip(results['target_acc'], results['rbf_test_acc'])],
    'Status': ['✓ Met' if rbf >= target else '✗ Miss' 
               for rbf, target in zip(results['rbf_test_acc'], results['target_acc'])],
    'Best C': results['rbf_best_C'],
    'Best γ': results['rbf_best_gamma'],
    'Support Vectors': results['rbf_n_support_vectors']
})

print("\n" + "=" * 100)
print("FINAL RESULTS SUMMARY TABLE")
print("=" * 100)
print(summary_df.to_string(index=False))
print("=" * 100)

output_dir = 'models/SVM'
os.makedirs(output_dir, exist_ok=True)
results_file = os.path.join(output_dir, 'svm_best_params.json')

results_to_save = {
    'n': results['n'],
    'linear_test_acc': results['linear_test_acc'],
    'rbf_test_acc': results['rbf_test_acc'],
    'target_acc': results['target_acc'],
    'linear_best_C': results['linear_best_C'],
    'rbf_best_C': results['rbf_best_C'],
    'rbf_best_gamma': [str(g) for g in results['rbf_best_gamma']],  # Convert to string for JSON
    'rbf_n_support_vectors': results['rbf_n_support_vectors']
}

with open(results_file, 'w') as f:
    json.dump(results_to_save, f, indent=2)

print(f"\nResults saved to '{results_file}'")
print(f"  You can now use the 'SVM_Results_Visualization.ipynb' notebook to regenerate plots.")
