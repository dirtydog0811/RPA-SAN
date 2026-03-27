import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score, precision_score,
    roc_auc_score, confusion_matrix, classification_report
)
from typing import Dict, List, Tuple
import json
import matplotlib.pyplot as plt
import seaborn as sns


class Evaluator:

    def __init__(self, mode: str = 'supervised', num_classes: int = 2):
        self.mode = mode
        self.num_classes = num_classes

        print(f"Evaluator initialized:")
        print(f"  Mode: {mode}")
        print(f"  Number of classes: {num_classes}")

    def evaluate(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        probabilities: Optional[np.ndarray] = None
    ) -> Dict:
        if self.mode == 'supervised':
            return self._evaluate_supervised(predictions, labels, probabilities)
        elif self.mode == 'weakly_supervised':
            return self._evaluate_weakly_supervised(predictions, labels, probabilities)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _evaluate_supervised(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        probabilities: Optional[np.ndarray] = None
    ) -> Dict:
        acc = accuracy_score(labels, predictions)

        if self.num_classes == 2:
            f1 = f1_score(labels, predictions, average='binary')
            recall = recall_score(labels, predictions, average='binary')
            precision = precision_score(labels, predictions, average='binary')
        else:
            f1 = f1_score(labels, predictions, average='macro')
            recall = recall_score(labels, predictions, average='macro')
            precision = precision_score(labels, predictions, average='macro')

        if probabilities is not None:
            if self.num_classes == 2:
                auc = roc_auc_score(labels, probabilities[:, 1])
            else:
                try:
                    auc = roc_auc_score(labels, probabilities, multi_class='ovr', average='macro')
                except:
                    auc = 0.0
        else:
            auc = 0.0

        cm = confusion_matrix(labels, predictions)

        metrics = {
            'accuracy': float(acc),
            'f1': float(f1),
            'recall': float(recall),
            'precision': float(precision),
            'auc': float(auc),
            'confusion_matrix': cm.tolist()
        }

        return metrics

    def _evaluate_weakly_supervised(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        probabilities: Optional[np.ndarray] = None
    ) -> Dict:
        acc = accuracy_score(labels, predictions)

        if probabilities is not None:
            if self.num_classes == 2:
                auc = roc_auc_score(labels, probabilities[:, 1])
            else:
                try:
                    auc = roc_auc_score(labels, probabilities, multi_class='ovr', average='macro')
                except:
                    auc = 0.0
        else:
            auc = 0.0

        metrics = {
            'accuracy': float(acc),
            'auc': float(auc)
        }

        return metrics

    def print_metrics(self, metrics: Dict, prefix: str = ""):
        print(f"\n{prefix}Evaluation Metrics:")
        print("=" * 60)

        if self.mode == 'supervised':
            print(f"Accuracy:  {metrics['accuracy']:.4f}")
            print(f"AUC:       {metrics['auc']:.4f}")
            print(f"F1 Score:  {metrics['f1']:.4f}")
            print(f"Recall:    {metrics['recall']:.4f}")
            print(f"Precision: {metrics['precision']:.4f}")

            if 'confusion_matrix' in metrics:
                print(f"\nConfusion Matrix:")
                cm = np.array(metrics['confusion_matrix'])
                print(cm)

        elif self.mode == 'weakly_supervised':
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"AUC:      {metrics['auc']:.4f}")

        print("=" * 60)

    def plot_confusion_matrix(
        self,
        confusion_matrix: np.ndarray,
        save_path: str,
        class_names: Optional[List[str]] = None
    ):
        if class_names is None:
            class_names = [f"Class {i}" for i in range(self.num_classes)]

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Confusion matrix saved to: {save_path}")


class MultiSeedEvaluator:

    def __init__(self, mode: str = 'supervised', num_classes: int = 2, seeds: List[int] = None):
        self.mode = mode
        self.num_classes = num_classes

        if seeds is None:
            self.seeds = [42, 123, 456, 789, 2024]
        else:
            self.seeds = seeds

        self.evaluator = Evaluator(mode=mode, num_classes=num_classes)

        print(f"Multi-Seed Evaluator initialized:")
        print(f"  Mode: {mode}")
        print(f"  Number of classes: {num_classes}")
        print(f"  Seeds: {self.seeds}")

    def aggregate_results(self, all_results: List[Dict]) -> Dict:
        aggregated = {}

        metric_keys = all_results[0].keys()
        metric_keys = [k for k in metric_keys if k != 'confusion_matrix']

        for key in metric_keys:
            values = [r[key] for r in all_results]
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'values': values
            }

        if 'confusion_matrix' in all_results[0]:
            cms = [np.array(r['confusion_matrix']) for r in all_results]
            aggregated['confusion_matrix'] = {
                'mean': np.mean(cms, axis=0).tolist(),
                'std': np.std(cms, axis=0).tolist()
            }

        return aggregated

    def print_aggregated_results(self, aggregated: Dict, prefix: str = ""):
        print(f"\n{prefix}Aggregated Results (5 seeds):")
        print("=" * 60)

        if self.mode == 'supervised':
            metrics = ['accuracy', 'auc', 'f1', 'recall', 'precision']
        else:
            metrics = ['accuracy', 'auc']

        for metric in metrics:
            if metric in aggregated:
                mean = aggregated[metric]['mean']
                std = aggregated[metric]['std']
                print(f"{metric.capitalize():12s}: {mean:.4f} ± {std:.4f}")

        print("=" * 60)

    def save_results(self, aggregated: Dict, save_path: str):
        with open(save_path, 'w') as f:
            json.dump(aggregated, f, indent=2)

        print(f"Results saved to: {save_path}")


if __name__ == '__main__':
    evaluator = Evaluator(mode='supervised', num_classes=2)

    predictions = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0])
    labels = np.array([0, 1, 0, 0, 1, 0, 1, 1, 0, 1])
    probabilities = np.random.rand(10, 2)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

    metrics = evaluator.evaluate(predictions, labels, probabilities)
    evaluator.print_metrics(metrics)

    multi_evaluator = MultiSeedEvaluator(mode='supervised', num_classes=2)

    all_results = []
    for seed in multi_evaluator.seeds:
        np.random.seed(seed)
        pred = np.random.randint(0, 2, 100)
        lab = np.random.randint(0, 2, 100)
        prob = np.random.rand(100, 2)
        prob = prob / prob.sum(axis=1, keepdims=True)

        result = evaluator.evaluate(pred, lab, prob)
        all_results.append(result)

    aggregated = multi_evaluator.aggregate_results(all_results)
    multi_evaluator.print_aggregated_results(aggregated)
