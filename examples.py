#!/usr/bin/env python3
"""
Usage Examples for DSSCE Pipeline
Demonstrates common workflows and how to use each module
"""

import numpy as np
import json
import os
from scipy.sparse import load_npz

# =============================================================================
# EXAMPLE 1: Minimal Usage - Just Run Everything
# =============================================================================

def example_1_minimal():
    """Simplest possible usage: 3 function calls"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Minimal Usage")
    print("="*70)

    from build_co_association import load_predictions, construct_co_association_matrix
    from scce_clustering_optimization import DSSCEOptimizer
    import numpy as np

    # Load base clusterings
    predictions, model_names = load_predictions("BaseClusterings")
    print(f"Loaded {len(predictions)} base clusterings")

    # Build co-association matrix
    S = construct_co_association_matrix(predictions)
    print(f"Built co-association matrix: {S.shape}")

    # Run optimization
    n_samples, n_clusters = predictions.shape[1], int(np.max(predictions)) + 1
    X = np.random.randn(n_samples, 50)  # Placeholder features

    optimizer = DSSCEOptimizer(n_clusters=n_clusters)
    optimizer.fit(X, predictions, S, verbose=True)

    # Get results
    labels = optimizer.predict()
    print(f"Final clusters: {np.bincount(labels)}")


# =============================================================================
# EXAMPLE 2: With Feature Data
# =============================================================================

def example_2_with_features():
    """Use actual feature data"""
    print("\n" + "="*70)
    print("EXAMPLE 2: With Feature Data")
    print("="*70)

    from feature_preprocessing import load_and_preprocess
    from build_co_association import load_predictions
    from scipy.sparse import load_npz
    from scce_clustering_optimization import DSSCEOptimizer
    import numpy as np

    # Load and preprocess features
    feature_file = "myfeatures.npy"  # Replace with your data
    if os.path.exists(feature_file):
        X, pipeline_info = load_and_preprocess(
            feature_file,
            standardize=True,
            normalize=True,
            pca_dim=100
        )
    else:
        print(f"Feature file {feature_file} not found, using random data")
        X = np.random.randn(1000, 50)
        pipeline_info = None

    # Get base clusterings
    predictions, _ = load_predictions("BaseClusterings")
    S = load_npz("BaseClusterings/co_association_matrix.npz")

    # Optimize
    n_clusters = int(np.max(predictions)) + 1
    optimizer = DSSCEOptimizer(n_clusters=n_clusters, alpha=0.1, beta=1.0)
    optimizer.fit(X, predictions, S)

    # Get latent representations
    latent = optimizer.get_latent_representation(X)
    print(f"Latent space shape: {latent.shape}")

    # Save
    np.save("latent_space.npy", latent)
    optimizer.save_model("model.json")


# =============================================================================
# EXAMPLE 3: Parameter Tuning
# =============================================================================

def example_3_parameter_tuning():
    """Automatic hyperparameter tuning"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Parameter Tuning")
    print("="*70)

    from parameter_tuning import ParameterTuner
    from build_co_association import load_predictions
    from scipy.sparse import load_npz
    import numpy as np

    # Load data
    predictions, _ = load_predictions("BaseClusterings")
    S = load_npz("BaseClusterings/co_association_matrix.npz")
    X = np.random.randn(predictions.shape[1], 50)
    n_clusters = int(np.max(predictions)) + 1

    # Run tuning
    tuner = ParameterTuner(X, predictions, S, n_clusters)
    best_params, best_optimizer, results = tuner.grid_search(
        alpha_range=[0.01, 0.1, 1.0],
        beta_range=[0.1, 1.0, 10.0],
        verbose=True
    )

    print(f"\nBest parameters found:")
    print(f"  alpha = {best_params['alpha']}")
    print(f"  beta = {best_params['beta']}")

    # Save results
    tuner.save_tuning_results("tuning_results.json")
    tuner.plot_results("tuning_plot.png")


# =============================================================================
# EXAMPLE 4: Evaluation with Ground Truth
# =============================================================================

def example_4_evaluation():
    """Comprehensive evaluation"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Evaluation Metrics")
    print("="*70)

    from evaluation_metrics import ClusteringEvaluator
    from build_co_association import load_predictions
    from scce_clustering_optimization import DSSCEOptimizer
    from scipy.sparse import load_npz
    import numpy as np

    # Load and optimize
    predictions, _ = load_predictions("BaseClusterings")
    S = load_npz("BaseClusterings/co_association_matrix.npz")
    X = np.random.randn(predictions.shape[1], 50)
    n_clusters = int(np.max(predictions)) + 1

    optimizer = DSSCEOptimizer(n_clusters=n_clusters)
    optimizer.fit(X, predictions, S)
    labels = optimizer.predict()

    # Evaluate
    evaluator = ClusteringEvaluator()

    # Unsupervised metrics (always available)
    print("\nUnsupervised metrics:")
    unsupervised = evaluator.unsupervised_metrics(X, labels)
    for metric, value in unsupervised.items():
        print(f"  {metric}: {value:.4f}")

    # If ground truth available
    ground_truth = np.random.randint(0, n_clusters, X.shape[0])
    print("\nSupervised metrics (with ground truth):")
    supervised = evaluator.supervised_metrics(ground_truth, labels)
    for metric, value in supervised.items():
        print(f"  {metric}: {value:.4f}")

    # Ensemble consistency
    print("\nEnsemble consistency:")
    consistency = evaluator.ensemble_consistency(labels, predictions)
    print(f"  Average ARI: {consistency['average_consistency_ARI']:.4f}")

    # Stability
    print("\nStability analysis:")
    stability = evaluator.cluster_stability(X, labels, n_trials=5)
    print(f"  Mean stability: {stability['mean_stability']:.4f}")

    # Generate report
    summary = evaluator.cluster_quality_summary(
        X, labels, ground_truth, predictions
    )
    ClusteringEvaluator.print_summary(summary)

    # Save report
    evaluator.generate_report(X, labels, ground_truth, predictions,
                              "evaluation.json")


# =============================================================================
# EXAMPLE 5: Complete Pipeline Programmatically
# =============================================================================

def example_5_complete_pipeline():
    """Full pipeline in code"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Complete Pipeline")
    print("="*70)

    from run_complete_pipeline import run_complete_pipeline

    results = run_complete_pipeline(
        feature_path=None,  # Use random if no file
        n_clusters=5,
        base_dir="BaseClusterings",
        tune_params=False,  # Set to True for grid search
        ground_truth_path=None,
        alpha=0.1,
        beta=1.0,
        verbose=True
    )

    print(f"\nResults received:")
    print(f"  Final labels: {len(np.unique(results['final_labels']))} clusters")
    print(f"  Latent space: {results['X_latent'].shape}")
    print(f"  Convergence: {results['metadata']['optimization']['convergence_iterations']} iterations")


# =============================================================================
# EXAMPLE 6: Reusing Trained Model on New Data
# =============================================================================

def example_6_reuse_model():
    """Load a trained model and apply to new data"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Reusing Trained Model")
    print("="*70)

    from scce_clustering_optimization import DSSCEOptimizer
    import numpy as np

    # Train and save (first time)
    print("Training model...")
    optimizer = DSSCEOptimizer(n_clusters=5, alpha=0.1, beta=1.0)
    X_train = np.random.randn(100, 50)
    predictions = np.random.randint(0, 5, (3, 100))
    optimizer.fit(X_train, predictions, verbose=False)
    optimizer.save_model("trained_model.json")

    # Load and apply to new data
    print("\nLoading model for new data...")
    new_optimizer = DSSCEOptimizer(n_clusters=5)
    new_optimizer.load_model("trained_model.json")

    # Apply to new samples
    X_new = np.random.randn(50, 50)
    new_labels = new_optimizer.predict(X_new)
    print(f"Predicted clusters for new data: {np.bincount(new_labels)}")

    # Get latent representations
    latent_new = new_optimizer.get_latent_representation(X_new)
    print(f"Latent representations shape: {latent_new.shape}")


# =============================================================================
# EXAMPLE 7: Custom Feature Preprocessing
# =============================================================================

def example_7_custom_preprocessing():
    """Custom preprocessing pipeline"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Custom Feature Preprocessing")
    print("="*70)

    from feature_preprocessing import FeaturePreprocessor
    import numpy as np

    # Generate sample data
    X = np.random.randn(1000, 100)
    print(f"Original shape: {X.shape}")

    # Step 1: Remove low-variance features
    X, indices = FeaturePreprocessor.remove_dim_features(X, threshold=0.01)
    print(f"After removing low-var: {X.shape}")

    # Step 2: Standardize
    X, mean, std = FeaturePreprocessor.standardize(X)
    print(f"Standardized: mean={mean.mean():.4f}, std={std.mean():.4f}")

    # Step 3: Normalize (L2)
    X = FeaturePreprocessor.normalize(X, method='l2')
    print(f"After L2 normalization done")

    # Step 4: PCA reduction
    X, pca_model = FeaturePreprocessor.pca_reduction(X, n_components=100)
    print(f"After PCA: {X.shape}")

    # Or use the complete pipeline
    print("\nUsing complete pipeline...")
    X_complete, pipeline_info = FeaturePreprocessor.preprocessing_pipeline(
        np.random.randn(1000, 100),
        standardize=True,
        normalize=True,
        remove_low_var=True,
        pca_dim=100
    )
    print(f"Complete pipeline result: {X_complete.shape}")


# =============================================================================
# EXAMPLE 8: Comparing Different Hyperparameters
# =============================================================================

def example_8_compare_hyperparams():
    """Compare clustering quality for different hyperparameters"""
    print("\n" + "="*70)
    print("EXAMPLE 8: Comparing Hyperparameters")
    print("="*70)

    from evaluation_metrics import ClusteringEvaluator
    from scce_clustering_optimization import DSSCEOptimizer
    from build_co_association import load_predictions
    from scipy.sparse import load_npz
    import numpy as np

    # Load data
    predictions, _ = load_predictions("BaseClusterings")
    S = load_npz("BaseClusterings/co_association_matrix.npz")
    X = np.random.randn(predictions.shape[1], 50)
    n_clusters = int(np.max(predictions)) + 1

    # Test different parameters
    params = [
        {'alpha': 0.01, 'beta': 0.1},
        {'alpha': 0.1, 'beta': 1.0},
        {'alpha': 1.0, 'beta': 10.0},
    ]

    results_list = []
    evaluator = ClusteringEvaluator()

    for param in params:
        print(f"\nTesting alpha={param['alpha']}, beta={param['beta']}...")

        optimizer = DSSCEOptimizer(
            n_clusters=n_clusters,
            alpha=param['alpha'],
            beta=param['beta']
        )
        optimizer.fit(X, predictions, S, verbose=False)
        labels = optimizer.predict()

        metrics = evaluator.unsupervised_metrics(X, labels)
        results_list.append({
            'params': param,
            'silhouette': metrics.get('Silhouette'),
            'davies_bouldin': metrics.get('Davies-Bouldin')
        })

        print(f"  Silhouette: {metrics.get('Silhouette', np.nan):.4f}")
        print(f"  Davies-Bouldin: {metrics.get('Davies-Bouldin', np.nan):.4f}")

    # Summarize
    print("\nSummary:")
    for result in results_list:
        print(f"  {result['params']}: Silhouette={result['silhouette']:.4f}")


# =============================================================================
# Main
# =============================================================================

def main():
    """Run all examples"""
    import sys

    if len(sys.argv) > 1:
        example_num = sys.argv[1]
        example_map = {
            '1': example_1_minimal,
            '2': example_2_with_features,
            '3': example_3_parameter_tuning,
            '4': example_4_evaluation,
            '5': example_5_complete_pipeline,
            '6': example_6_reuse_model,
            '7': example_7_custom_preprocessing,
            '8': example_8_compare_hyperparams,
        }

        if example_num in example_map:
            try:
                example_map[example_num]()
            except Exception as e:
                print(f"Error running example: {e}")
        else:
            print(f"Unknown example: {example_num}")
            print(f"Available: {', '.join(example_map.keys())}")
    else:
        print("\nDSSCE Examples")
        print("-" * 70)
        print("Usage: python examples.py <example_number>")
        print("\nAvailable examples:")
        print("  1 - Minimal usage")
        print("  2 - With feature data")
        print("  3 - Parameter tuning")
        print("  4 - Evaluation metrics")
        print("  5 - Complete pipeline")
        print("  6 - Reuse trained model")
        print("  7 - Custom preprocessing")
        print("  8 - Compare hyperparameters")
        print("\nExample: python examples.py 1")


if __name__ == "__main__":
    main()

