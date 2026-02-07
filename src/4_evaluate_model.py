"""
Speech Emotion Recognition - Model Evaluation
Bước 4: Đánh giá chi tiết và visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)
from sklearn.model_selection import train_test_split
from tensorflow import keras
import json


def load_model_and_data():
    """Load trained model và test data"""
    # Load model
    model = keras.models.load_model('models/best_model.h5')

    # Load data
    X = np.load('data/processed/mel_spectrograms.npy')
    y = np.load('data/processed/labels.npy')

    # Load label encoder
    classes = np.load('models/label_encoder_classes.npy', allow_pickle=True)

    # Load training info
    with open('models/training_info.json', 'r') as f:
        training_info = json.load(f)

    return model, X, y, classes, training_info


def prepare_test_data(X, y, classes):
    """Chuẩn bị test data"""
    from sklearn.preprocessing import LabelEncoder

    # Encode labels
    le = LabelEncoder()
    le.classes_ = classes
    y_encoded = le.transform(y)

    # Convert to categorical
    y_categorical = keras.utils.to_categorical(y_encoded, len(classes))

    # Split (same random_state as training)
    _, X_test, _, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
    )

    return X_test, y_test


def plot_confusion_matrix(y_true, y_pred, classes, save_path='results/confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu confusion matrix: {save_path}")


def plot_normalized_confusion_matrix(y_true, y_pred, classes,
                                     save_path='results/confusion_matrix_normalized.png'):
    """Plot normalized confusion matrix (percentage)"""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='YlOrRd',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Percentage'})
    plt.title('Normalized Confusion Matrix (%)', fontsize=16, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu normalized confusion matrix: {save_path}")


def plot_classification_report(y_true, y_pred, classes,
                               save_path='results/classification_report.png'):
    """Visualize classification report"""
    report = classification_report(y_true, y_pred, target_names=classes,
                                   output_dict=True)

    # Convert to DataFrame
    df = pd.DataFrame(report).transpose()
    # Remove accuracy, macro avg, weighted avg and support
    df = df.iloc[:-3, :-1]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    metrics = ['precision', 'recall', 'f1-score']
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    for idx, (metric, color) in enumerate(zip(metrics, colors)):
        values = df[metric].values
        axes[idx].barh(classes, values, color=color, alpha=0.7)
        axes[idx].set_xlabel(metric.capitalize(), fontsize=12)
        axes[idx].set_xlim([0, 1])
        axes[idx].set_title(f'{metric.capitalize()} per Class', fontsize=14)
        axes[idx].grid(axis='x', alpha=0.3)

        # Add value labels
        for i, v in enumerate(values):
            axes[idx].text(v + 0.02, i, f'{v:.2f}',
                           va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu classification report: {save_path}")


def plot_per_class_accuracy(y_true, y_pred, classes,
                            save_path='results/per_class_accuracy.png'):
    """Plot accuracy cho từng class"""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    plt.figure(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(classes)))
    bars = plt.bar(classes, per_class_acc, color=colors, alpha=0.8)

    plt.ylabel('Accuracy', fontsize=12)
    plt.xlabel('Emotion', fontsize=12)
    plt.title('Per-Class Accuracy', fontsize=14, pad=20)
    plt.ylim([0, 1])
    plt.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                 f'{height:.2%}', ha='center', va='bottom', fontsize=10)

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Đã lưu per-class accuracy: {save_path}")


def analyze_errors(y_true, y_pred, classes, top_n=5):
    """Phân tích các lỗi phổ biến nhất"""
    cm = confusion_matrix(y_true, y_pred)

    # Find top confused pairs
    errors = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i][j] > 0:
                errors.append({
                    'true': classes[i],
                    'predicted': classes[j],
                    'count': cm[i][j]
                })

    # Sort by count
    errors = sorted(errors, key=lambda x: x['count'], reverse=True)

    print("\n" + "="*60)
    print(f"TOP {top_n} CONFUSED EMOTION PAIRS")
    print("="*60)
    for idx, error in enumerate(errors[:top_n], 1):
        print(f"{idx}. True: {error['true']:12s} → Predicted: {error['predicted']:12s} "
              f"({error['count']:3d} times)")
    print("="*60)

    return errors


def generate_evaluation_report(y_true, y_pred, classes, training_info,
                               save_path='results/evaluation_report.txt'):
    """Tạo báo cáo đánh giá chi tiết"""
    report = []
    report.append("="*60)
    report.append("SPEECH EMOTION RECOGNITION - EVALUATION REPORT")
    report.append("="*60)
    report.append("")

    # Model info
    report.append("MODEL INFORMATION:")
    report.append("-"*60)
    report.append(f"Architecture: {training_info.get('architecture', 'N/A')}")
    report.append(f"Input shape: {training_info.get('input_shape', 'N/A')}")
    report.append(
        f"Number of classes: {training_info.get('num_classes', 'N/A')}")
    report.append(f"Classes: {', '.join(classes)}")
    report.append("")

    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )

    report.append("OVERALL METRICS:")
    report.append("-"*60)
    report.append(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    report.append(f"Weighted Precision: {precision:.4f}")
    report.append(f"Weighted Recall: {recall:.4f}")
    report.append(f"Weighted F1-Score: {f1:.4f}")
    report.append("")

    # Per-class metrics
    report.append("PER-CLASS METRICS:")
    report.append("-"*60)
    class_report = classification_report(y_true, y_pred, target_names=classes)
    report.append(class_report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    report.append("")
    report.append("CONFUSION MATRIX:")
    report.append("-"*60)

    # Header
    header = "True\\Pred".ljust(
        12) + "".join([c[:8].ljust(10) for c in classes])
    report.append(header)

    # Rows
    for i, true_class in enumerate(classes):
        row = true_class[:10].ljust(
            12) + "".join([str(cm[i][j]).ljust(10) for j in range(len(classes))])
        report.append(row)

    report.append("")
    report.append("="*60)

    # Save report
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))

    print(f"✓ Đã lưu evaluation report: {save_path}")

    # Print to console
    print("\n" + '\n'.join(report))


def main():
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - MODEL EVALUATION")
    print("="*60)

    # Load model and data
    print("\n1. Loading model and data...")
    model, X, y, classes, training_info = load_model_and_data()

    # Prepare test data
    print("\n2. Preparing test data...")
    X_test, y_test = prepare_test_data(X, y, classes)

    # Make predictions
    print("\n3. Making predictions...")
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_test, axis=1)

    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Create results directory
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    # Plot confusion matrices
    print("\n4. Generating visualizations...")
    plot_confusion_matrix(y_true, y_pred, classes)
    plot_normalized_confusion_matrix(y_true, y_pred, classes)
    plot_classification_report(y_true, y_pred, classes)
    plot_per_class_accuracy(y_true, y_pred, classes)

    # Analyze errors
    print("\n5. Analyzing errors...")
    errors = analyze_errors(y_true, y_pred, classes, top_n=5)

    # Generate report
    print("\n6. Generating evaluation report...")
    generate_evaluation_report(y_true, y_pred, classes, training_info)

    print("\n✅ HOÀN THÀNH BƯỚC 4!")
    print("\nKết quả đã được lưu trong thư mục 'results/':")
    print("  - confusion_matrix.png")
    print("  - confusion_matrix_normalized.png")
    print("  - classification_report.png")
    print("  - per_class_accuracy.png")
    print("  - evaluation_report.txt")
    print("\nTiếp theo: Chạy 5_demo.py để test với file audio mới")


if __name__ == "__main__":
    main()
