#!/usr/bin/env python3
"""
Complete End-to-End DSSCE Pipeline
Integrates: feature loading, parameter tuning, optimization, and evaluation
"""

import numpy as np
import json
import os
import sys
import argparse
from scipy.sparse import load_npz

# Resolve the directory this script lives in so that:
#   1. All default paths (BaseClusterings/, new/output/) are relative to the project,
#      not to wherever the user happens to invoke Python from.
#   2. Sibling modules (build_co_association, etc.) can always be imported.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from build_co_association import load_predictions, construct_co_association_matrix
from scce_clustering_optimization import DSSCEOptimizer
from parameter_tuning import ParameterTuner
from evaluation_metrics import ClusteringEvaluator
from feature_preprocessing import load_and_preprocess


def run_complete_pipeline(feature_path=None, n_clusters=None,
                         base_dir=None,
                         output_dir=None,
                         tune_params=False, ground_truth_path=None,
                         alpha=0.1, beta=1.0, pca_dim=100,
                         selection_strategy="stable", strict_paper=False, verbose=True):
    """
    Run complete DSSCE pipeline with all stages.

    Parameters:
    -----------
    feature_path : str
        Path to feature file (required for best results)
    n_clusters : int
        Number of clusters (auto-detect if None)
    base_dir : str
        Directory with base clustering results.
        Defaults to BaseClusterings/ next to this script.
    output_dir : str
        Directory where the unified ensemble JSON is written.
        Defaults to new/output/ next to this script.
    tune_params : bool
        Enable parameter tuning via grid search
    ground_truth_path : str
        Path to ground truth labels for evaluation
    alpha : float
        Initial alpha parameter
    beta : float
        Initial beta parameter
    pca_dim : int
        PCA dimensionality used during preprocessing
    selection_strategy : str
        Final label selection strategy passed to DSSCEOptimizer.predict()
    strict_paper : bool
        If True, recompute S each iteration to match paper-style DSSCE updates
    verbose : bool
        Print progress

    Returns:
    --------
    results : dict
        Complete pipeline results
    """
    # Resolve default paths relative to the project directory
    if base_dir is None:
        base_dir = os.path.join(_SCRIPT_DIR, "BaseClusterings")
    if output_dir is None:
        output_dir = os.path.join(_SCRIPT_DIR, "output")

    base_dir  = os.path.abspath(base_dir)
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("\n" + "=" * 70)
        print("COMPLETE DSSCE PIPELINE")
        print("=" * 70)

    # =========================================================================
    # Stage 1: Load Features
    # =========================================================================
    if verbose:
        print("\n[STAGE 1] Loading and Preprocessing Features")
        print("-" * 70)

    if feature_path and os.path.exists(feature_path):
        try:
            X, pipeline_info = load_and_preprocess(
                feature_path,
                standardize=True,
                normalize=True,
                remove_low_var=True,
                pca_dim=pca_dim,
                verbose=verbose
            )
        except Exception as e:
            print(f"Error loading features: {e}")
            print("Using random features instead")
            X = None
            pipeline_info = None
    else:
        X = None
        pipeline_info = None
        if verbose:
            print("No feature file provided - will use random features")

    # =========================================================================
    # Stage 2: Load Base Clusterings & Co-association Matrix
    # =========================================================================
    if verbose:
        print("\n[STAGE 2] Loading Base Clusterings")
        print("-" * 70)

    predictions, model_names = load_predictions(base_dir)

    if len(predictions) == 0:
        print("Error: No base clusterings found!")
        return None

    n_samples = predictions.shape[1]
    n_base_clusterings = predictions.shape[0]
    if n_clusters is None:
        n_clusters = int(np.max(predictions)) + 1

    if X is not None and X.shape[0] != n_samples:
        raise ValueError(
            f"Feature/sample mismatch: X has {X.shape[0]} rows but base clusterings have {n_samples} samples"
        )

    if verbose:
        print(f"Loaded {n_base_clusterings} base clusterings: {model_names}")
        print(f"Samples: {n_samples}, Clusters: {n_clusters}")

    # Build or load co-association matrix
    co_assoc_path = os.path.join(base_dir, "co_association_matrix.npz")
    if os.path.exists(co_assoc_path):
        co_assoc = load_npz(co_assoc_path)
        if verbose:
            print(f"Loaded co-association matrix from {co_assoc_path}")
    else:
        if verbose:
            print("Building co-association matrix...")
        co_assoc = construct_co_association_matrix(predictions, model_names)
        from scipy.sparse import save_npz
        os.makedirs(base_dir, exist_ok=True)
        save_npz(co_assoc_path, co_assoc.tocsr())

    # Generate features if not provided
    if X is None:
        X = np.random.randn(n_samples, 50)
        if verbose:
            print(f"Generated random features: {X.shape}")

    # =========================================================================
    # Stage 3: Parameter Tuning (Optional)
    # =========================================================================
    if tune_params:
        if verbose:
            print("\n[STAGE 3] Parameter Tuning via Grid Search")
            print("-" * 70)

        tuner = ParameterTuner(
            X, predictions, co_assoc, n_clusters, n_base_clusterings,
            selection_strategy=selection_strategy
        )
        best_params, best_optimizer, tuning_results = tuner.grid_search(
            alpha_range=[0.01, 0.05, 0.1, 0.5, 1.0],
            beta_range=[0.1, 0.5, 1.0, 5.0, 10.0],
            verbose=verbose
        )

        # Save tuning results
        tuning_path = os.path.join(base_dir, "parameter_tuning_results.json")
        tuner.save_tuning_results(tuning_path)

        # Update parameters from tuning
        alpha = best_params['alpha']
        beta = best_params['beta']
        optimizer = best_optimizer

    else:
        # Skip tuning, use provided parameters
        if verbose:
            print("\n[STAGE 3] Skipping Parameter Tuning")
            print(f"Using: alpha={alpha}, beta={beta}")

        optimizer = None

    # =========================================================================
    # Stage 4: Model Optimization
    # =========================================================================
    if verbose:
        print("\n[STAGE 4] DSSCE Optimization")
        print("-" * 70)

    if optimizer is None:
        optimizer = DSSCEOptimizer(
            n_clusters=n_clusters,
            n_base_clusterings=n_base_clusterings,
            alpha=alpha,
            beta=beta,
            max_iterations=80,
            tolerance=0.01
        )

        optimizer.fit(
            X, predictions, co_assoc,
            update_s_each_iteration=strict_paper,
            verbose=verbose
        )

    # =========================================================================
    # Stage 5: Extract Results
    # =========================================================================
    if verbose:
        print("\n[STAGE 5] Extracting Results")
        print("-" * 70)

    final_labels = optimizer.predict(strategy=selection_strategy)
    latent_space = optimizer.get_latent_representation(X)

    if verbose:
        cluster_dist = np.bincount(final_labels)
        print(f"Cluster distribution: {cluster_dist}")
        print(f"Latent space: {latent_space.shape}")

    # =========================================================================
    # Stage 6: Evaluation
    # =========================================================================
    if verbose:
        print("\n[STAGE 6] Evaluation Metrics")
        print("-" * 70)

    evaluator = ClusteringEvaluator()

    # Load ground truth if provided
    ground_truth = None
    if ground_truth_path and os.path.exists(ground_truth_path):
        try:
            if ground_truth_path.endswith('.json'):
                with open(ground_truth_path) as f:
                    data = json.load(f)
                    ground_truth = np.array(data.get('labels', data.get('true_labels')))
            elif ground_truth_path.endswith('.npy'):
                ground_truth = np.load(ground_truth_path)
            if verbose and ground_truth is not None:
                print(f"Loaded ground truth labels (n={len(ground_truth)})")
        except Exception as e:
            print(f"Could not load ground truth: {e}")

    # Generate evaluation report
    report_path = os.path.join(base_dir, "evaluation_report.json")
    report = evaluator.generate_report(
        X, final_labels,
        true_labels=ground_truth,
        base_predictions=predictions,
        filepath=report_path
    )

    # Pretty print summary
    ClusteringEvaluator.print_summary(report['evaluation_summary'])

    # =========================================================================
    # Stage 7: Save All Results
    # =========================================================================
    if verbose:
        print("\n[STAGE 7] Saving Results")
        print("-" * 70)

    os.makedirs(base_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(base_dir, "dssce_model.json")
    optimizer.save_model(model_path)

    # Save latent representations
    latent_path = os.path.join(base_dir, "latent_representations.npy")
    np.save(latent_path, latent_space)

    # Save cluster assignments (legacy internal format)
    labels_path = os.path.join(base_dir, "final_cluster_assignments.json")
    with open(labels_path, 'w') as f:
        json.dump({'labels': final_labels.tolist()}, f)

    # --- Unified output (same schema as unified_DCN.json etc.) ---
    unified_out = {
        "model": "DSSCE_Pipeline",
        "true_labels":       ground_truth.tolist() if ground_truth is not None else [],
        "predicted_labels":  final_labels.tolist()
    }
    unified_path = os.path.join(output_dir, "unified_DSSCE_Pipeline.json")
    with open(unified_path, 'w') as f:
        json.dump(unified_out, f)
    if verbose:
        print(f"  Unified result -> {unified_path}")

    # Save complete metadata
    metadata = {
        'timestamp': str(np.datetime64('now')),
        'configuration': {
            'n_clusters': n_clusters,
            'n_samples': n_samples,
            'n_features': X.shape[1],
            'n_base_models': len(predictions),
            'base_models': model_names,
            'alpha': float(alpha),
            'beta': float(beta),
            'pca_dim': int(pca_dim),
            'selection_strategy': selection_strategy,
            'strict_paper': bool(strict_paper)
        },
        'preprocessing': pipeline_info,
        'optimization': {
            'convergence_iterations': len(optimizer.objective_history),
            'final_objective': float(optimizer.objective_history[-1]),
            'parameters_tuned': tune_params
        },
        'results': {
            'cluster_distribution': np.bincount(final_labels).tolist(),
            'evaluation_summary': report['evaluation_summary']
        }
    }

    metadata_path = os.path.join(output_dir, "pipeline_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    if verbose:
        print(f"  Model:         {model_path}")
        print(f"  Latent space:  {latent_path}")
        print(f"  Labels:        {labels_path}")
        print(f"  Unified JSON:  {unified_path}")
        print(f"  Evaluation:    {report_path}")
        print(f"  Metadata:      {metadata_path}")

    # =========================================================================
    # Summary
    # =========================================================================
    if verbose:
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Base dir:    {base_dir}")
        print(f"Output dir:  {output_dir}")
        print("=" * 70 + "\n")

    return {
        'optimizer':         optimizer,
        'X':                 X,
        'X_latent':          latent_space,
        'final_labels':      final_labels,
        'ground_truth':      ground_truth,
        'base_predictions':  predictions,
        'metadata':          metadata,
        'evaluation':        report['evaluation_summary'],
        'evaluator':         evaluator,
        'output_dir':        output_dir,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Complete DSSCE Clustering Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_complete_pipeline.py --features data.npy
    python run_complete_pipeline.py --features data.npy --tune-params --pca-dim 100
  python run_complete_pipeline.py --features data.npy --ground-truth labels.json
    python run_complete_pipeline.py --features data.npy --alpha 0.5 --beta 2.0 --selection-strategy best_refined
        """
    )

    parser.add_argument('--features', type=str, default=None,
                       help='Path to feature file (.npy, .json, .csv, etc.)')
    parser.add_argument('--base-dir', type=str,
                       default=None,
                       help='Directory with base clustering results '
                            '(default: BaseClusterings/ next to this script)')
    parser.add_argument('--output-dir', type=str,
                       default=None,
                       help='Where to write the unified JSON and metadata '
                            '(default: output/ next to this script)')
    parser.add_argument('--n-clusters', type=int, default=None,
                       help='Number of clusters (auto-detect if not set)')
    parser.add_argument('--alpha', type=float, default=0.1,
                       help='Regularization strength (default: 0.1)')
    parser.add_argument('--beta', type=float, default=1.0,
                       help='Ensemble similarity weight (default: 1.0)')
    parser.add_argument('--pca-dim', type=int, default=100,
                       help='PCA dimensionality for feature preprocessing (default: 100)')
    parser.add_argument('--selection-strategy', type=str, default='stable',
                       choices=['stable', 'best_refined', 'paper', 'reconstruction', 'majority', 'vote'],
                       help='Final label selection strategy')
    parser.add_argument('--strict-paper', action='store_true',
                       help='Recompute S each iteration (paper-style updates)')
    parser.add_argument('--tune-params', action='store_true',
                       help='Enable parameter tuning via grid search')
    parser.add_argument('--ground-truth', type=str, default=None,
                       help='Path to ground truth labels for evaluation')
    parser.add_argument('--verbose', action='store_true', default=True,
                       help='Print detailed progress (default: True)')

    args = parser.parse_args()

    # Run pipeline
    results = run_complete_pipeline(
        feature_path=args.features,
        n_clusters=args.n_clusters,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        tune_params=args.tune_params,
        ground_truth_path=args.ground_truth,
        alpha=args.alpha,
        beta=args.beta,
        pca_dim=args.pca_dim,
        selection_strategy=args.selection_strategy,
        strict_paper=args.strict_paper,
        verbose=args.verbose
    )

    if results:
        out = results['output_dir']
        print("\nKey outputs:")
        print(f"  Final cluster labels: {len(np.unique(results['final_labels']))} clusters")
        print(f"  Latent representations: {results['X_latent'].shape}")
        print(f"  Output files in: {out}/")


if __name__ == "__main__":
    main()
