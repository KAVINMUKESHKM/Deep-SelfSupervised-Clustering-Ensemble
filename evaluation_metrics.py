#!/usr/bin/env python3
"""
Comprehensive Evaluation Metrics for DSSCE
Includes clustering quality metrics and comparison with base clusterings
"""

import numpy as np
import json
import os
from sklearn.metrics import (
    adjusted_rand_score, normalized_mutual_info_score,
    homogeneity_score, completeness_score, v_measure_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)


class ClusteringEvaluator:
    """
    Comprehensive evaluation of clustering results.
    """

    def __init__(self, n_clusters=None):
        self.n_clusters = n_clusters
        self.metrics = {}

    def supervised_metrics(self, true_labels, predicted_labels):
        """
        Compute supervised metrics (requires ground truth labels).

        Metrics:
        - ARI (Adjusted Rand Index): [-1, 1], higher is better
        - NMI (Normalized Mutual Information): [0, 1], higher is better
        - Homogeneity: [0, 1], higher is better
        - Completeness: [0, 1], higher is better
        - V-Measure: [0, 1], higher is better
        """
        metrics = {}

        try:
            metrics['ARI'] = float(adjusted_rand_score(true_labels, predicted_labels))
        except Exception as e:
            metrics['ARI'] = np.nan

        try:
            metrics['NMI'] = float(normalized_mutual_info_score(true_labels, predicted_labels))
        except Exception as e:
            metrics['NMI'] = np.nan

        try:
            metrics['Homogeneity'] = float(homogeneity_score(true_labels, predicted_labels))
        except Exception as e:
            metrics['Homogeneity'] = np.nan

        try:
            metrics['Completeness'] = float(completeness_score(true_labels, predicted_labels))
        except Exception as e:
            metrics['Completeness'] = np.nan

        try:
            metrics['V-Measure'] = float(v_measure_score(true_labels, predicted_labels))
        except Exception as e:
            metrics['V-Measure'] = np.nan

        return metrics

    def unsupervised_metrics(self, X, predicted_labels):
        """
        Compute unsupervised metrics (no ground truth needed).

        Metrics:
        - Silhouette Coefficient: [-1, 1], higher is better
        - Davies-Bouldin Index: [0, ∞), lower is better
        - Calinski-Harabasz Index: [0, ∞), higher is better
        """
        metrics = {}

        try:
            metrics['Silhouette'] = float(silhouette_score(X, predicted_labels))
        except Exception as e:
            metrics['Silhouette'] = np.nan

        try:
            metrics['Davies-Bouldin'] = float(davies_bouldin_score(X, predicted_labels))
        except Exception as e:
            metrics['Davies-Bouldin'] = np.nan

        try:
            metrics['Calinski-Harabasz'] = float(calinski_harabasz_score(X, predicted_labels))
        except Exception as e:
            metrics['Calinski-Harabasz'] = np.nan

        return metrics

    def ensemble_consistency(self, final_labels, base_predictions):
        """
        Measure consistency between final ensemble result and base clusterings.

        Returns:
        --------
        consistency_scores : dict
            ARI between final labels and each base clustering
        average_consistency : float
            Mean ARI across all base clusterings
        """
        consistency_scores = {}
        aris = []

        for i, base_pred in enumerate(base_predictions):
            try:
                ari = adjusted_rand_score(base_pred, final_labels)
                consistency_scores[f'Base_{i}'] = float(ari)
                aris.append(ari)
            except:
                consistency_scores[f'Base_{i}'] = np.nan

        avg_consistency = float(np.nanmean(aris)) if aris else 0.0

        return {
            'consistency_with_base': consistency_scores,
            'average_consistency_ARI': avg_consistency,
            'std_consistency_ARI': float(np.nanstd(aris)) if aris else 0.0
        }

    def cluster_stability(self, X, labels, n_samples_per_trial=None, n_trials=10):
        """
        Estimate clustering stability via subsampling.

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        labels : ndarray
            Cluster assignments
        n_samples_per_trial : int
            Subsample size (default: 80% of data)
        n_trials : int
            Number of trials

        Returns:
        --------
        stability_metrics : dict
                Stability indicators
        """
        if n_samples_per_trial is None:
            n_samples_per_trial = int(0.8 * X.shape[0])

        stabilities = []

        for trial in range(n_trials):
            # Random subsample
            indices = np.random.choice(X.shape[0], n_samples_per_trial, replace=False)
            X_subsample = X[indices]
            labels_subsample = labels[indices]

            # Compute silhouette on subsample
            try:
                sil = silhouette_score(X_subsample, labels_subsample)
                stabilities.append(sil)
            except:
                pass

        mean_stability = float(np.mean(stabilities)) if stabilities else 0.0
        std_stability = float(np.std(stabilities)) if stabilities else 0.0

        return {
            'mean_stability': mean_stability,
            'std_stability': std_stability,
            'stability_scores': stabilities
        }

    def cluster_quality_summary(self, X, predicted_labels, true_labels=None,
                               base_predictions=None):
        """
        Generate comprehensive quality summary.

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        predicted_labels : ndarray
            Final cluster assignments
        true_labels : ndarray, optional
            Ground truth labels
        base_predictions : ndarray, optional
            Base clustering predictions for consistency check

        Returns:
        --------
        summary : dict
            Complete evaluation summary
        """
        summary = {
            'cluster_distribution': np.bincount(predicted_labels).tolist(),
            'n_clusters_found': len(np.unique(predicted_labels)),
            'sample_distribution_stats': {
                'min': int(np.min(np.bincount(predicted_labels))),
                'max': int(np.max(np.bincount(predicted_labels))),
                'mean': float(np.mean(np.bincount(predicted_labels))),
                'std': float(np.std(np.bincount(predicted_labels)))
            }
        }

        # Unsupervised metrics (always available)
        unsupervised = self.unsupervised_metrics(X, predicted_labels)
        summary['unsupervised_metrics'] = unsupervised

        # Supervised metrics (if ground truth available)
        if true_labels is not None:
            supervised = self.supervised_metrics(true_labels, predicted_labels)
            summary['supervised_metrics'] = supervised

        # Ensemble consistency (if base predictions available)
        if base_predictions is not None:
            consistency = self.ensemble_consistency(predicted_labels, base_predictions)
            summary['ensemble_metrics'] = consistency

        # Stability analysis
        stability = self.cluster_stability(X, predicted_labels, n_trials=10)
        summary['stability_analysis'] = stability

        return summary

    def generate_report(self, X, predicted_labels, true_labels=None,
                       base_predictions=None, filepath=None):
        """
        Generate detailed evaluation report and save to file.
        """
        summary = self.cluster_quality_summary(
            X, predicted_labels, true_labels, base_predictions
        )

        report = {
            'timestamp': str(np.datetime64('now')),
            'evaluation_summary': summary,
            'interpretation': self._interpret_metrics(summary)
        }

        if filepath:
            os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
            with open(filepath, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"Evaluation report saved: {filepath}")

        return report

    def _interpret_metrics(self, summary):
        """Generate interpretation of metrics."""
        interpretation = {}

        # Silhouette interpretation
        if 'unsupervised_metrics' in summary:
            sil = summary['unsupervised_metrics'].get('Silhouette', np.nan)
            if not np.isnan(sil):
                if sil > 0.7:
                    interpretation['silhouette_quality'] = "Excellent"
                elif sil > 0.5:
                    interpretation['silhouette_quality'] = "Good"
                elif sil > 0.25:
                    interpretation['silhouette_quality'] = "Fair"
                else:
                    interpretation['silhouette_quality'] = "Poor"

        # Cluster balance
        dist = summary['cluster_distribution']
        if len(dist) > 0:
            balance_ratio = np.max(dist) / (np.mean(dist) + 1e-10)
            if balance_ratio < 1.5:
                interpretation['cluster_balance'] = "Well-balanced"
            elif balance_ratio < 2.5:
                interpretation['cluster_balance'] = "Moderate imbalance"
            else:
                interpretation['cluster_balance'] = "High imbalance"

        return interpretation

    @staticmethod
    def print_summary(summary):
        """Pretty-print evaluation summary."""
        print("\n" + "=" * 60)
        print("CLUSTERING EVALUATION SUMMARY")
        print("=" * 60)

        print(f"\nCluster Information:")
        print(f"  Clusters found: {summary['n_clusters_found']}")
        print(f"  Distribution: {summary['cluster_distribution']}")
        dist_stats = summary['sample_distribution_stats']
        print(f"  Min size: {dist_stats['min']}, Max size: {dist_stats['max']}, "
              f"Mean: {dist_stats['mean']:.1f}")

        if 'unsupervised_metrics' in summary:
            print(f"\nUnsupervised Metrics (no ground truth needed):")
            for metric, value in summary['unsupervised_metrics'].items():
                if not np.isnan(value):
                    print(f"  {metric}: {value:.4f}")

        if 'supervised_metrics' in summary:
            print(f"\nSupervised Metrics (ground truth comparison):")
            for metric, value in summary['supervised_metrics'].items():
                if not np.isnan(value):
                    print(f"  {metric}: {value:.4f}")

        if 'ensemble_metrics' in summary:
            print(f"\nEnsemble Consistency:")
            ens = summary['ensemble_metrics']
            print(f"  Average ARI with base clusterings: {ens['average_consistency_ARI']:.4f}")
            print(f"  Std Dev: {ens['std_consistency_ARI']:.4f}")

        if 'stability_analysis' in summary:
            print(f"\nStability Analysis:")
            stab = summary['stability_analysis']
            print(f"  Mean stability: {stab['mean_stability']:.4f}")
            print(f"  Std Dev: {stab['std_stability']:.4f}")

        print("\n" + "=" * 60)


def evaluate_dssce_results(X, final_labels, base_predictions, true_labels=None,
                           output_dir="BaseClusterings"):
    """
    Convenience function to run full evaluation.
    """
    evaluator = ClusteringEvaluator()

    # Generate summary
    summary = evaluator.cluster_quality_summary(
        X, final_labels, true_labels, base_predictions
    )

    # Print summary
    ClusteringEvaluator.print_summary(summary)

    # Save report
    report_path = os.path.join(output_dir, "evaluation_report.json")
    evaluator.generate_report(X, final_labels, true_labels, base_predictions, report_path)

    return summary, evaluator


# Backward compatibility alias for existing callers.
evaluate_scce_results = evaluate_dssce_results


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    n_samples, n_features = 1000, 50

    # Generate synthetic data
    X = np.random.randn(n_samples, n_features)

    # Generate synthetic predictions
    true_labels = np.repeat(np.arange(5), n_samples // 5)
    predicted_labels = true_labels + np.random.randint(-1, 2, n_samples)
    predicted_labels = np.clip(predicted_labels, 0, 4)

    # Base predictions (simulating consensus)
    base_predictions = [
        true_labels + np.random.randint(-1, 2, n_samples),
        true_labels + np.random.randint(-1, 2, n_samples),
        true_labels + np.random.randint(-1, 2, n_samples)
    ]
    base_predictions = [np.clip(p, 0, 4) for p in base_predictions]

    # Evaluate
    evaluator = ClusteringEvaluator()
    summary = evaluator.cluster_quality_summary(
        X, predicted_labels, true_labels, base_predictions
    )

    ClusteringEvaluator.print_summary(summary)
