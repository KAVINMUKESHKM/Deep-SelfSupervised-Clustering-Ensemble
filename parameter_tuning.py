#!/usr/bin/env python3
"""
Parameter Tuning Module for DSSCE
Implements grid search with cross-validation for optimal hyperparameters
"""

import numpy as np
import json
import os
from itertools import product
from scce_clustering_optimization import DSSCEOptimizer
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics.pairwise import pairwise_distances


class ParameterTuner:
    """
    Automatic parameter tuning for DSSCE using grid search + validation metrics.
    """

    def __init__(self, X, predictions, co_association_matrix, n_clusters, n_base_clusterings=None,
                 selection_strategy="stable"):
        """
        Initialize tuner with data.

        Parameters:
        -----------
        X : ndarray
            Feature matrix (n_samples, n_features)
        predictions : ndarray
            Base clustering predictions
        co_association_matrix : sparse or dense
            Co-association matrix
        n_clusters : int
            Number of target clusters
        n_base_clusterings : int, optional
            Number of base clusterings (auto-detect if None)
        selection_strategy : str
            Final label selection strategy passed to DSSCEOptimizer.predict()
        """
        self.X = X
        self.predictions = predictions
        self.co_association_matrix = co_association_matrix
        self.n_clusters = n_clusters
        self.n_base_clusterings = n_base_clusterings or predictions.shape[0]
        self.selection_strategy = selection_strategy
        self.results = []

    def intrinsic_validation_metrics(self, labels, X):
        """
        Compute intrinsic validation metrics.

        Metrics:
        - Silhouette Score: [-1, 1], higher is better
        - Davies-Bouldin Index: [0, ∞), lower is better
        - Calinski-Harabasz Index: [0, ∞), higher is better
        """
        metrics = {}

        try:
            metrics['silhouette'] = silhouette_score(X, labels)
        except:
            metrics['silhouette'] = -1.0

        try:
            metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
        except:
            metrics['davies_bouldin'] = np.inf

        try:
            metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
        except:
            metrics['calinski_harabasz'] = 0.0

        return metrics

    def grid_search(self, alpha_range=None, beta_range=None, verbose=True):
        """
        Grid search over hyperparameter space.

        Parameters:
        -----------
        alpha_range : list or tuple
            Values of alpha to try (default: [0.01, 0.1, 0.5, 1.0])
        beta_range : list or tuple
            Values of beta to try (default: [0.1, 0.5, 1.0, 5.0, 10.0])
        verbose : bool
            Print progress

        Returns:
        --------
        best_params : dict
            Best parameters found
        results_df : list of dict
            All results for analysis
        """

        if alpha_range is None:
            alpha_range = [0.01, 0.05, 0.1, 0.5, 1.0]
        if beta_range is None:
            beta_range = [0.1, 0.5, 1.0, 5.0, 10.0]

        if verbose:
            print(f"Grid search: {len(alpha_range)} x {len(beta_range)} = "
                  f"{len(alpha_range) * len(beta_range)} configurations")
            print(f"Alpha range: {alpha_range}")
            print(f"Beta range: {beta_range}")

        total_configs = len(alpha_range) * len(beta_range)
        current = 0

        best_score = -np.inf
        best_params = None
        best_optimizer = None

        for alpha, beta in product(alpha_range, beta_range):
            current += 1

            if verbose:
                print(f"\n[{current}/{total_configs}] Testing alpha={alpha}, beta={beta}")

            try:
                # Train model
                optimizer = DSSCEOptimizer(
                    n_clusters=self.n_clusters,
                    n_base_clusterings=self.n_base_clusterings,
                    alpha=alpha,
                    beta=beta,
                    max_iterations=80,
                    tolerance=0.01
                )

                optimizer.fit(self.X, self.predictions, self.co_association_matrix, verbose=False)

                # Get predictions
                labels = optimizer.predict(strategy=self.selection_strategy)

                # Transform to latent space
                X_latent = optimizer.get_latent_representation(self.X)

                # Compute validation metrics
                metrics = self.intrinsic_validation_metrics(labels, X_latent)

                # Combined score (normalized silhouette + inverse davies-bouldin)
                silhouette = metrics['silhouette']
                davies_bouldin = metrics['davies_bouldin']
                calinski_harabasz = metrics['calinski_harabasz']

                # Composite score (higher is better)
                if davies_bouldin == np.inf or davies_bouldin == 0:
                    combined_score = silhouette + calinski_harabasz / 100
                else:
                    combined_score = silhouette + (1.0 / (1.0 + davies_bouldin)) + calinski_harabasz / 100

                result = {
                    'alpha': alpha,
                    'beta': beta,
                    'silhouette': float(silhouette),
                    'davies_bouldin': float(davies_bouldin) if davies_bouldin != np.inf else 999,
                    'calinski_harabasz': float(calinski_harabasz),
                    'combined_score': float(combined_score),
                    'final_objective': float(optimizer.objective_history[-1]),
                    'convergence_iterations': len(optimizer.objective_history),
                    'cluster_distribution': np.bincount(labels).tolist()
                }

                self.results.append(result)

                if verbose:
                    print(f"  Silhouette: {silhouette:.4f}")
                    print(f"  Davies-Bouldin: {davies_bouldin:.4f}")
                    print(f"  Calinski-Harabasz: {calinski_harabasz:.2f}")
                    print(f"  Combined Score: {combined_score:.4f}")

                if combined_score > best_score:
                    best_score = combined_score
                    best_params = {'alpha': alpha, 'beta': beta}
                    best_optimizer = optimizer

            except Exception as e:
                print(f"  Error: {e}")
                continue

        if verbose:
            print("\n" + "=" * 60)
            print(f"Best parameters found:")
            print(f"  alpha={best_params['alpha']}, beta={best_params['beta']}")
            print(f"  Combined Score: {best_score:.4f}")
            print("=" * 60)

        return best_params, best_optimizer, self.results

    def save_tuning_results(self, filepath):
        """Save grid search results to JSON."""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Tuning results saved: {filepath}")

    def plot_results(self, save_path=None):
        """Visualize tuning results."""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
        except ImportError:
            print("matplotlib not installed, skipping visualization")
            return

        if len(self.results) == 0:
            print("No results to plot")
            return

        alphas = [r['alpha'] for r in self.results]
        betas = [r['beta'] for r in self.results]
        scores = [r['combined_score'] for r in self.results]
        silhouettes = [r['silhouette'] for r in self.results]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Scatter plot: Combined Score
        scatter1 = axes[0].scatter(alphas, betas, c=scores, cmap='viridis', s=100)
        axes[0].set_xlabel('Alpha')
        axes[0].set_ylabel('Beta')
        axes[0].set_title('Combined Score (Higher is Better)')
        plt.colorbar(scatter1, ax=axes[0])

        # Scatter plot: Silhouette
        scatter2 = axes[1].scatter(alphas, betas, c=silhouettes, cmap='plasma', s=100)
        axes[1].set_xlabel('Alpha')
        axes[1].set_ylabel('Beta')
        axes[1].set_title('Silhouette Score (Higher is Better)')
        plt.colorbar(scatter2, ax=axes[1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Tuning visualization saved: {save_path}")
        else:
            plt.show()


def tune_dssce_parameters(X, predictions, co_association_matrix, n_clusters,
                          base_dir="BaseClusterings", verbose=True,
                          selection_strategy="stable"):
    """
    Convenience function to run full parameter tuning.

    Returns best parameters and optimizer.
    """
    n_base_clusterings = predictions.shape[0]
    tuner = ParameterTuner(
        X, predictions, co_association_matrix, n_clusters, n_base_clusterings,
        selection_strategy=selection_strategy
    )

    best_params, best_optimizer, results = tuner.grid_search(
        alpha_range=[0.01, 0.05, 0.1, 0.5, 1.0],
        beta_range=[0.1, 0.5, 1.0, 5.0, 10.0],
        verbose=verbose
    )

    # Save results
    results_path = os.path.join(base_dir, "parameter_tuning_results.json")
    tuner.save_tuning_results(results_path)

    # Plot results
    plot_path = os.path.join(base_dir, "parameter_tuning_plot.png")
    tuner.plot_results(plot_path)

    return best_params, best_optimizer, tuner


if __name__ == "__main__":
    # Example usage
    from build_co_association import load_predictions, construct_co_association_matrix
    from scipy.sparse import load_npz

    base_dir = "BaseClusterings"

    # Load data
    predictions, _ = load_predictions(base_dir)
    n_samples, n_clusters = predictions.shape[1], int(np.max(predictions)) + 1

    # Generate sample features (replace with actual data)
    X = np.random.randn(n_samples, 50)

    # Load or build co-association matrix
    co_assoc_path = os.path.join(base_dir, "co_association_matrix.npz")
    if os.path.exists(co_assoc_path):
        co_assoc = load_npz(co_assoc_path)
    else:
        print("Building co-association matrix...")
        co_assoc = construct_co_association_matrix(predictions)

    # Run tuning
    best_params, best_optimizer, tuner = tune_dssce_parameters(
        X, predictions, co_assoc, n_clusters, base_dir, verbose=True
    )

    print(f"\nBest parameters: {best_params}")


# Backward compatibility alias for existing callers.
tune_scce_parameters = tune_dssce_parameters
