#!/usr/bin/env python3
"""
Feature Loading and Preprocessing Module for DSSCE
Handles various data formats and preprocessing pipelines
"""

import numpy as np
import json
import os
from pathlib import Path


class FeatureLoader:
    """
    Load and preprocess features from various formats.
    """

    SUPPORTED_FORMATS = ['.npy', '.npz', '.json', '.csv', '.txt', '.pkl', '.h5']

    @staticmethod
    def load_features(filepath, verbose=True):
        """
        Load features from file.

        Supports:
        - .npy: NumPy binary format
        - .npz: NumPy compressed archive
        - .json: JSON format
        - .csv/.txt: Comma/space-separated values
        - .pkl: Pickle format
        - .h5: HDF5 format

        Parameters:
        -----------
        filepath : str
            Path to feature file
        verbose : bool
            Print information

        Returns:
        --------
        X : ndarray
            Feature matrix (n_samples, n_features)
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        filepath = Path(filepath)
        suffix = filepath.suffix.lower()

        if verbose:
            print(f"Loading features from: {filepath}")

        if suffix == '.npy':
            X = np.load(filepath)

        elif suffix == '.npz':
            data = np.load(filepath)
            # Try to extract array from npz
            if 'features' in data:
                X = data['features']
            elif len(data.files) > 0:
                X = data[data.files[0]]
            else:
                raise ValueError("No data found in npz file")

        elif suffix == '.json':
            with open(filepath) as f:
                data = json.load(f)
            if isinstance(data, dict):
                if 'features' in data:
                    X = np.array(data['features'])
                elif 'data' in data:
                    X = np.array(data['data'])
                else:
                    # Try first key
                    X = np.array(list(data.values())[0])
            else:
                X = np.array(data)

        elif suffix in ['.csv', '.txt']:
            X = np.loadtxt(filepath, delimiter=',' if suffix == '.csv' else None)

        elif suffix == '.pkl':
            import pickle
            with open(filepath, 'rb') as f:
                X = pickle.load(f)
            X = np.array(X)

        elif suffix == '.h5':
            try:
                import h5py
                with h5py.File(filepath, 'r') as f:
                    # Try common key names
                    if 'features' in f:
                        X = np.array(f['features'])
                    elif 'data' in f:
                        X = np.array(f['data'])
                    else:
                        X = np.array(f[list(f.keys())[0]])
            except ImportError:
                raise ImportError("h5py required for HDF5 files: pip install h5py")

        else:
            raise ValueError(f"Unsupported format: {suffix}")

        if verbose:
            print(f"  Shape: {X.shape}")
            print(f"  Dtype: {X.dtype}")
            print(f"  Min: {X.min():.4f}, Max: {X.max():.4f}, Mean: {X.mean():.4f}")

        return np.asarray(X, dtype=np.float32)

    @staticmethod
    def save_features(X, filepath, format='npy', verbose=True):
        """
        Save features to file.

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        filepath : str
            Output path
        format : str
            Output format (npy, npz, json, csv)
        verbose : bool
            Print information
        """
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)

        if format == 'npy':
            np.save(filepath, X)
        elif format == 'npz':
            np.savez(filepath, features=X)
        elif format == 'json':
            data = {'features': X.tolist()}
            with open(filepath, 'w') as f:
                json.dump(data, f)
        elif format == 'csv':
            np.savetxt(filepath, X, delimiter=',')
        else:
            raise ValueError(f"Unsupported format: {format}")

        if verbose:
            print(f"Features saved to: {filepath}")


class FeaturePreprocessor:
    """
    Preprocessing pipeline for clustering features.
    """

    @staticmethod
    def standardize(X, mean=None, std=None, verbose=True):
        """
        Standardize features (zero mean, unit variance).

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        mean : ndarray, optional
            Pre-computed mean (for test data)
        std : ndarray, optional
            Pre-computed std (for test data)

        Returns:
        --------
        X_scaled : ndarray
            Standardized features
        mean : ndarray
            Feature means
        std : ndarray
            Feature stds
        """
        if mean is None:
            mean = np.mean(X, axis=0)
        if std is None:
            std = np.std(X, axis=0)

        # Avoid division by zero
        std[std == 0] = 1.0

        X_scaled = (X - mean) / std

        if verbose:
            print(f"Standardized: mean={mean.mean():.4f}, std={std.mean():.4f}")

        return X_scaled, mean, std

    @staticmethod
    def normalize(X, method='l2', verbose=True):
        """
        Normalize features.

        Methods:
        - 'l2': L2 norm (Euclidean) - default for clustering
        - 'l1': L1 norm (Manhattan)
        - 'max': Maximum absolute value
        - 'minmax': Scale to [0, 1]

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        method : str
            Normalization method
        verbose : bool
            Print information

        Returns:
        --------
        X_normalized : ndarray
            Normalized features
        """
        if method == 'l2':
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X_normalized = X / norms

        elif method == 'l1':
            norms = np.sum(np.abs(X), axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X_normalized = X / norms

        elif method == 'max':
            max_vals = np.max(np.abs(X), axis=1, keepdims=True)
            max_vals[max_vals == 0] = 1.0
            X_normalized = X / max_vals

        elif method == 'minmax':
            X_min = np.min(X, axis=0)
            X_max = np.max(X, axis=0)
            X_range = X_max - X_min
            X_range[X_range == 0] = 1.0
            X_normalized = (X - X_min) / X_range

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        if verbose:
            print(f"Normalized with {method}: norm={np.linalg.norm(X_normalized[0]):.4f}")

        return X_normalized

    @staticmethod
    def remove_dim_features(X, threshold=0.01, verbose=True):
        """
        Remove features with low variance (uninformative).

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        threshold : float
            Variance threshold (ratio of max variance)
        verbose : bool
            Print information

        Returns:
        --------
        X_filtered : ndarray
            Filtered feature matrix
        selected_indices : ndarray
            Indices of selected features
        """
        variances = np.var(X, axis=0)
        max_var = np.max(variances)
        selected = variances > (threshold * max_var)
        X_filtered = X[:, selected]

        if verbose:
            removed = (~selected).sum()
            print(f"Removed {removed} low-variance features ({selected.sum()} remaining)")

        return X_filtered, np.where(selected)[0]

    @staticmethod
    def pca_reduction(X, n_components=50, verbose=True):
        """
        PCA dimensionality reduction.

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        n_components : int
            Target dimensionality

        Returns:
        --------
        X_pca : ndarray
            PCA-transformed features
        pca_model : dict
            PCA transformation parameters
        """
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            raise ImportError("scikit-learn required: pip install scikit-learn")

        n_components = min(n_components, X.shape[1], X.shape[0] - 1)

        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)

        if verbose:
            explained_var = np.sum(pca.explained_variance_ratio_)
            print(f"PCA: {X.shape[1]} -> {n_components} dims "
                  f"(explained variance: {explained_var:.2%})")

        pca_model = {
            'n_components': n_components,
            'mean': pca.mean_.tolist(),
            'components': pca.components_.tolist(),
            'explained_variance_ratio': pca.explained_variance_ratio_.tolist()
        }

        return X_pca, pca_model

    @staticmethod
    def preprocessing_pipeline(X, standardize=True, normalize=True,
                              remove_low_var=True, pca_dim=None, verbose=True):
        """
        Complete preprocessing pipeline.

        Parameters:
        -----------
        X : ndarray
            Feature matrix
        standardize : bool
            Apply standardization
        normalize : bool
            Apply L2 normalization
        remove_low_var : bool
            Remove low-variance features
        pca_dim : int, optional
            Apply PCA to this dimensionality
        verbose : bool
            Print progress

        Returns:
        --------
        X_processed : ndarray
            Preprocessed features
        pipeline_info : dict
            Pipeline parameters for reproducibility
        """
        if verbose:
            print("\n" + "=" * 60)
            print("PREPROCESSING PIPELINE")
            print("=" * 60)
            print(f"Initial shape: {X.shape}")

        pipeline_info = {'steps': []}

        # Step 1: Remove low-variance features
        if remove_low_var:
            X, selected_indices = FeaturePreprocessor.remove_dim_features(X, verbose=verbose)
            pipeline_info['steps'].append({
                'name': 'remove_low_variance',
                'selected_indices': selected_indices.tolist(),
                'n_removed': len(selected_indices)
            })

        # Step 2: Standardization
        if standardize:
            X, mean, std = FeaturePreprocessor.standardize(X, verbose=verbose)
            pipeline_info['steps'].append({
                'name': 'standardize',
                'mean': mean.tolist(),
                'std': std.tolist()
            })

        # Step 3: Normalization
        if normalize:
            X = FeaturePreprocessor.normalize(X, method='l2', verbose=verbose)
            pipeline_info['steps'].append({'name': 'normalize_l2'})

        # Step 4: PCA reduction
        if pca_dim is not None and pca_dim < X.shape[1]:
            X, pca_model = FeaturePreprocessor.pca_reduction(X, pca_dim, verbose=verbose)
            pipeline_info['steps'].append({'name': 'pca', 'pca_model': pca_model})

        if verbose:
            print(f"Final shape: {X.shape}")
            print("=" * 60 + "\n")

        return X, pipeline_info

    @staticmethod
    def save_pipeline_info(pipeline_info, filepath):
        """Save preprocessing pipeline for reproducibility."""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(pipeline_info, f, indent=2)
        print(f"Pipeline info saved: {filepath}")


def load_and_preprocess(filepath, standardize=True, normalize=True,
                       remove_low_var=True, pca_dim=50, verbose=True):
    """
    Convenience function: load and preprocess features in one call.

    Parameters:
    -----------
    filepath : str
        Path to feature file
    standardize : bool
        Apply standardization
    normalize : bool
        Apply normalization
    remove_low_var : bool
        Remove low-variance features
    pca_dim : int
        PCA dimensionality
    verbose : bool
        Print progress

    Returns:
    --------
    X_processed : ndarray
        Preprocessed features
    pipeline_info : dict
        Pipeline parameters
    """
    # Load
    X = FeatureLoader.load_features(filepath, verbose=verbose)

    # Preprocess
    X_processed, pipeline_info = FeaturePreprocessor.preprocessing_pipeline(
        X, standardize=standardize, normalize=normalize,
        remove_low_var=remove_low_var, pca_dim=pca_dim, verbose=verbose
    )

    return X_processed, pipeline_info


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Load and preprocess features")
    parser.add_argument('input', help='Input feature file')
    parser.add_argument('--output', default=None, help='Save processed features')
    parser.add_argument('--standardize', action='store_true', default=True)
    parser.add_argument('--normalize', action='store_true', default=True)
    parser.add_argument('--pca', type=int, default=50, help='PCA dimensionality')
    parser.add_argument('--verbose', action='store_true', default=True)

    args = parser.parse_args()

    # Load and preprocess
    X, pipeline_info = load_and_preprocess(
        args.input,
        standardize=args.standardize,
        normalize=args.normalize,
        pca_dim=args.pca,
        verbose=args.verbose
    )

    # Save if requested
    if args.output:
        FeatureLoader.save_features(X, args.output, format='npy', verbose=True)
        pipeline_path = args.output.replace('.npy', '_pipeline.json')
        FeaturePreprocessor.save_pipeline_info(pipeline_info, pipeline_path)

    print(f"\nProcessed features shape: {X.shape}")
