import numpy as np
import os
from scipy.sparse import load_npz, csr_matrix
from scipy.optimize import minimize
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans
import json

class DSSCEOptimizer:
    """
    Deep Self supervised Clustering Ensemble (DSSCE) Optimizer
    Strictly implements Algorithm 1 from Wei et al., IEEE TPAMI 2025.

    Maintains T separate (U^(t), V^(t)) pairs for each base clustering,
    with ONE shared L transformation matrix and ONE shared S co-association matrix.
    """

    def __init__(self, n_clusters, n_base_clusterings=4, alpha=0.1, beta=1.0,
                 max_iterations=80, tolerance=0.01, random_state=42):
        """
        Parameters:
        -----------
        n_clusters : int
            Number of target clusters
        n_base_clusterings : int
            Number of base clusterings T (typically 4 for DEC, IDEC, SDCN, VaDE)
        alpha : float
            Regularization strength for L matrix (default 0.1-1.0)
            Controls variability between current and previous base clustering results
        beta : float
            Ensemble similarity weight (default 0.1-10.0)
            Controls ensemble refinement degree
        max_iterations : int
            Maximum iterations (paper uses 80)
        tolerance : float
            Convergence threshold for objective change (paper uses 0.01)
        random_state : int
            For reproducibility
        """
        self.n_clusters = n_clusters
        self.n_base = n_base_clusterings
        self.alpha = alpha
        self.beta = beta
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_state = random_state
        np.random.seed(random_state)

        # Shared optimization variables
        self.L = None  # ONE shared linear transformation matrix (d → d')
        self.S = None  # ONE shared co-association matrix (n × n)

        # Base clustering-specific variables (lists of T matrices)
        self.U_list = []  # U^(t) for t=1..T, each (n × k)
        self.V_list = []  # V^(t) for t=1..T, each (k × d')

        self.X_transformed = None
        self.objective_history = []

    def compute_objective(self, X, U_list, V_list, S):
        """
        Compute objective function J from equation (10) in the paper:

        J = sum_t [ (1/n) * ||XL - U^(t)V^(t)||_F^2 + alpha * ||L||_F^2 ]
          + sum_t [ beta * ||U^(t)U^(t)T - S||_F^2 ]
        """
        from scipy.sparse import issparse

        if self.L is None or len(U_list) == 0 or len(V_list) == 0:
            return float('inf')

        n_samples = X.shape[0]
        X_transformed = X @ self.L
        obj = 0.0

        # Precompute S Frobenius norm once; keep sparse when available.
        if issparse(S):
            s_frob_sq = float(np.sum(S.data ** 2))
        else:
            s_frob_sq = float(np.linalg.norm(S, 'fro') ** 2)

        # Sum over all T base clusterings
        for t in range(len(U_list)):
            # First term: reconstruction error for clustering t
            reconstruction_error = np.linalg.norm(X_transformed - U_list[t] @ V_list[t], 'fro') ** 2
            obj += (1.0 / n_samples) * reconstruction_error

            # Second term: ensemble consistency for clustering t
            U_t = U_list[t]
            utu = U_t.T @ U_t
            uut_frob_sq = float(np.linalg.norm(utu, 'fro') ** 2)

            if issparse(S):
                su = S @ U_t
                inner = float(np.trace(U_t.T @ su))
            else:
                inner = float(np.trace(U_t.T @ (S @ U_t)))

            ensemble_frob_sq = uut_frob_sq + s_frob_sq - 2.0 * inner
            ensemble_error = self.beta * ensemble_frob_sq
            obj += ensemble_error

        # Regularization (shared across all)
        regularization = self.alpha * np.linalg.norm(self.L, 'fro') ** 2
        obj += regularization

        return obj

    def optimize_L(self, X, U_list, V_list, alpha=None):
        """
        Optimize shared linear transformation matrix L (closed-form).
        Equation (12) extended for T base clusterings:

        L = (X^T X + alpha*n*I)^(-1) X^T [mean_t(U^(t)V^(t))]

        Where we aggregate all U^(t)V^(t) products.
        """
        if alpha is None:
            alpha = self.alpha

        n_samples, n_features = X.shape

        # Aggregate U^(t)V^(t) across all base clusterings
        UV_sum = np.zeros_like(U_list[0] @ V_list[0])
        for t in range(len(U_list)):
            UV_sum += U_list[t] @ V_list[t]
        UV_mean = UV_sum / len(U_list)

        try:
            # Compute L = (X^T X + alpha*n*I)^(-1) X^T UV_mean
            gram_matrix = X.T @ X + alpha * n_samples * np.eye(n_features)
            L = np.linalg.solve(gram_matrix, X.T @ UV_mean)
            return L
        except np.linalg.LinAlgError:
            print("Warning: Singular matrix in L optimization, using pseudo-inverse")
            gram_matrix = X.T @ X + alpha * n_samples * np.eye(n_features)
            L = np.linalg.pinv(gram_matrix) @ X.T @ UV_mean
            return L

    def optimize_V_t(self, X, L, U_t):
        """
        Optimize cluster centers V^(t) for base clustering t (Equation 13).
        V^(t)_k = mean of samples in cluster k of clustering t
        """
        X_transformed = X @ L
        V_t = np.zeros((self.n_clusters, X_transformed.shape[1]))

        for k in range(self.n_clusters):
            cluster_mask = np.argmax(U_t, axis=1) == k
            if np.sum(cluster_mask) > 0:
                V_t[k] = np.mean(X_transformed[cluster_mask], axis=0)
            else:
                # Empty cluster: initialize from random sample
                V_t[k] = X_transformed[np.random.randint(0, X_transformed.shape[0])]

        return V_t

    def optimize_U_t(self, X, L, V_t, S, U_t_init=None, beta=None, adaptive_lr=False):
        """
        Optimize cluster indicator U^(t) for base clustering t using projected gradient descent.
        Equation (15), solving for individual U^(t).

        Parameters:
        -----------
        adaptive_lr : bool
            If True, use an adaptive learning rate that decays over iterations
            to help convergence with high-quality DL base clusterings.
        """
        from scipy.sparse import issparse

        if beta is None:
            beta = self.beta

        n_samples = X.shape[0]
        X_transformed = X @ L

        # Initialize U^(t)
        if U_t_init is None:
            kmeans = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
            labels = kmeans.fit_predict(X_transformed)
            U_t = np.zeros((n_samples, self.n_clusters))
            U_t[np.arange(n_samples), labels] = 1.0
        else:
            U_t = U_t_init.copy()

        # Projected gradient descent (Equation 16)
        max_inner_iter = 20
        lr_init = 0.01

        for iter_inner in range(max_inner_iter):
            # Adaptive learning rate: decay over inner iterations
            if adaptive_lr:
                learning_rate = lr_init / (1.0 + 0.1 * iter_inner)
            else:
                learning_rate = lr_init

            # OPTIMIZATION: Avoid computing full n×n UUT matrix
            # Use: (UUT - S)@U = U@(U^T@U) - S@U  [U^T@U is only k×k]
            utu = U_t.T @ U_t  # Only k × k matrix

            # First term: reconstruction error gradient
            recon_grad = (-2.0 / n_samples) * (X_transformed - U_t @ V_t) @ V_t.T

            # Second term: ensemble consistency gradient (algebraically optimized)
            if hasattr(S, 'toarray'):  # S is sparse
                u_term = U_t @ utu
                s_term = S @ U_t
                ens_grad = (4.0 * beta / n_samples) * (u_term - s_term)
            else:  # S is dense (small dataset)
                U_U_T = U_t @ utu
                S_U = S @ U_t
                ens_grad = (4.0 * beta / n_samples) * (U_U_T - S_U)

            grad = recon_grad + ens_grad

            # Gradient descent step
            U_t_new = U_t - learning_rate * grad

            # Project to probability simplex
            U_t_new = np.maximum(U_t_new, 0)
            row_sums = U_t_new.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            U_t_new = U_t_new / row_sums

            # Check convergence
            if np.linalg.norm(U_t_new - U_t) < 1e-4:
                break
            U_t = U_t_new

        return U_t

    def optimize_S(self, U_list, n_samples, S_initial=None, model_weights=None):
        """
        Optimize co-association matrix S using NMF framework (Equation 6).
        For large n_samples, use sparse representation or pre-computed S.

        Parameters:
        -----------
        model_weights : array-like, optional
            Weight for each base clustering (e.g. proportional to individual ACC).
            If None, all base clusterings are weighted equally.
        """
        from scipy.sparse import csr_matrix, issparse

        # If S is provided (pre-computed), use it directly
        if S_initial is not None:
            if issparse(S_initial):
                return S_initial.toarray() if S_initial.shape[0] < 10000 else S_initial
            return S_initial

        # Normalize model_weights
        T = len(U_list)
        if model_weights is not None:
            w = np.array(model_weights, dtype=np.float64)
            w = w / w.sum()  # normalize to sum=1
        else:
            w = np.ones(T) / T

        # For large datasets, compute S from base clusterings sparsely
        if n_samples > 20000:
            from scipy.sparse import csr_matrix

            S_sum_sparse = None
            for t in range(T):
                U_hard = np.zeros_like(U_list[t])
                U_hard[np.arange(U_list[t].shape[0]), np.argmax(U_list[t], axis=1)] = 1.0

                UUT_sparse = csr_matrix(U_hard) @ csr_matrix(U_hard.T)
                UUT_sparse = UUT_sparse * w[t]

                if S_sum_sparse is None:
                    S_sum_sparse = UUT_sparse.asformat('csr')
                else:
                    S_sum_sparse = S_sum_sparse + UUT_sparse

            return S_sum_sparse
        else:
            UUT_sum = np.zeros((n_samples, n_samples))
            for t in range(T):
                UUT_sum += w[t] * (U_list[t] @ U_list[t].T)

            S = np.maximum(np.minimum(UUT_sum, 1.0), 0.0)
            return S

    def fit(self, X, predictions, co_association_matrix=None, update_s_each_iteration=False, verbose=True):
        """
        Fit DSSCE model following Algorithm 1 from the paper.

        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Input feature matrix
        predictions : array-like of shape (T, n_samples)
            Base clustering predictions from T models (DL models)
        co_association_matrix : sparse matrix, optional
            Pre-computed co-association matrix
        update_s_each_iteration : bool
            If True, recompute S from current U^(t) each iteration (paper-strict behavior).
            If False, keep the initial co-association matrix fixed as consensus target.
        verbose : bool
            Print progress
        """
        n_samples, n_features = X.shape
        T = predictions.shape[0]

        if verbose:
            print(f"\n{'='*70}")
            print("DSSCE OPTIMIZATION (Paper Algorithm 1)")
            print(f"{'='*70}")
            print(f"Configurations: T={T} base clusterings, k={self.n_clusters} clusters")
            print(f"Parameters: alpha={self.alpha}, beta={self.beta}")
            print(f"Features: {n_features} -> transformed space")

        # =====================================================================
        # Algorithm 1, Step 1: Initialize from base clusterings
        # =====================================================================
        if verbose:
            print(f"\n[Step 1] Initialize U^(t) from {T} base clusterings...")

        self.U_list = []
        self.V_list = []

        for t in range(T):
            # Initialize U^(t) from predictions[t]
            U_t = np.zeros((n_samples, self.n_clusters))
            U_t[np.arange(n_samples), predictions[t].astype(int)] = 1.0
            self.U_list.append(U_t)

        # Initialize L as identity
        self.L = np.eye(n_features)

        # Initialize V^(t) for each base clustering
        for t in range(T):
            V_t = self.optimize_V_t(X, self.L, self.U_list[t])
            self.V_list.append(V_t)

        if verbose:
            print(f"  U^(t) shape: {self.U_list[0].shape} for each t")
            print(f"  V^(t) shape: {self.V_list[0].shape} for each t")

        # Save original U_list for later refinement stability analysis
        self._original_U_list = [U_t.copy() for U_t in self.U_list]

        # =====================================================================
        # Algorithm 1, Steps 2-7: Iterative alternating optimization
        # =====================================================================
        if verbose:
            print(f"\n[Steps 2-7] Alternating optimization...")
            print(f"{'-'*70}")

        prev_objective = float('inf')

        for iteration in range(self.max_iterations):
            # Algorithm 1, Line 795: Compute S via Equation (6)
            # ===================================================
            if iteration == 0:
                # Initialize S from pre-computed co-association
                if co_association_matrix is not None:
                    if hasattr(co_association_matrix, 'toarray'):
                        S = co_association_matrix.toarray() if co_association_matrix.shape[0] < 10000 else co_association_matrix.copy()
                    else:
                        S = co_association_matrix.copy()
                else:
                    # Fallback: compute from current U
                    S = self.optimize_S(self.U_list, n_samples, S_initial=None)
            elif update_s_each_iteration:
                # Paper-strict option: refresh S from current refined assignments.
                S = self.optimize_S(self.U_list, n_samples, S_initial=None)

            self.S = S

            # Algorithm 1, Line 796: Compute L via Equation (12)
            self.L = self.optimize_L(X, self.U_list, self.V_list)

            # Algorithm 1, Lines 797-798: Update V^(t) and U^(t) for each t
            for t in range(T):
                # Line 797: update base clusterings centers V^(t) via Equation (13)
                self.V_list[t] = self.optimize_V_t(X, self.L, self.U_list[t])

                # Line 798: update cluster indicator U^(t) via Equation (17)
                self.U_list[t] = self.optimize_U_t(
                    X, self.L, self.V_list[t], S,
                    U_t_init=self.U_list[t], beta=self.beta
                )

            # Compute objective for convergence check
            current_objective = self.compute_objective(X, self.U_list, self.V_list, S)
            self.objective_history.append(current_objective)

            obj_change = abs(prev_objective - current_objective)

            if verbose and (iteration + 1) % 5 == 0:
                print(f"Iter {iteration+1:3d}/{self.max_iterations} | "
                      f"Objective: {current_objective:12.6f} | Change: {obj_change:10.6f}")

            # Convergence check (Algorithm 1, Line 793)
            if obj_change < self.tolerance:
                if verbose:
                    print(f"\n✓ Converged at iteration {iteration+1}")
                break

            prev_objective = current_objective

        self.X_transformed = X @ self.L

        if verbose:
            print(f"{'='*70}")
            print("OPTIMIZATION COMPLETED")
            print(f"{'='*70}\n")

        return self

    def predict(self, X=None, strategy="stable"):
        """
        Get final ensemble cluster assignments.

        Parameters:
        -----------
        X : array-like, optional
            Kept for backward compatibility.
        strategy : str
            Selection policy for the final clustering.
            - stable: choose the refined U^(t) that changed least from the original base clustering
            - best_refined / paper / reconstruction: choose the refined U^(t) with minimum reconstruction error
            - majority / vote: majority vote over the refined clusterings
        """
        strategy = (strategy or "stable").lower()

        if strategy in {"best_refined", "paper", "reconstruction"}:
            return self.predict_best_refined()

        if strategy in {"majority", "vote"}:
            return self.predict_ensemble_majority_vote()

        if len(self.U_list) == 0 or not hasattr(self, '_original_U_list'):
            return self.predict_best_refined()

        if strategy != "stable":
            raise ValueError(
                f"Unknown prediction strategy: {strategy}. "
                "Use stable, best_refined, paper, reconstruction, majority, or vote."
            )

        min_change = float('inf')
        best_idx = 0

        for t in range(len(self.U_list)):
            change = np.linalg.norm(self.U_list[t] - self._original_U_list[t], 'fro')
            if change < min_change:
                min_change = change
                best_idx = t

        return np.argmax(self.U_list[best_idx], axis=1)

    def predict_ensemble_majority_vote(self):
        """Alternative: Majority voting across all refined clusterings."""
        hard_assignments = [np.argmax(U_t, axis=1) for U_t in self.U_list]
        ensemble_labels = np.zeros(hard_assignments[0].shape[0], dtype=int)
        for i in range(hard_assignments[0].shape[0]):
            votes = [hard_assignments[t][i] for t in range(len(self.U_list))]
            unique_votes, counts = np.unique(votes, return_counts=True)
            ensemble_labels[i] = unique_votes[np.argmax(counts)]
        return ensemble_labels

    def predict_best_refined(self):
        """
        Select and return the BEST refined base clustering.

        Criterion: Minimum reconstruction error ||XL - U^(t)V^(t)||_F^2
        (Lower error = better fit to consensus S)

        Returns: Hard cluster assignments (labels) from best refined U^(t)
        """
        if self.L is None or len(self.U_list) == 0:
            raise ValueError("Model must be fitted first")

        X_transformed = self.X_transformed
        best_reconstruction_error = float('inf')
        best_idx = 0

        # Find base clustering with lowest reconstruction error
        for t in range(len(self.U_list)):
            recon_error = np.linalg.norm(X_transformed - self.U_list[t] @ self.V_list[t], 'fro') ** 2
            if recon_error < best_reconstruction_error:
                best_reconstruction_error = recon_error
                best_idx = t

        return np.argmax(self.U_list[best_idx], axis=1)

    def predict_consensus_spectral(self):
        """
        Alternative prediction: Apply spectral clustering directly on the
        refined co-association matrix S. This avoids the issue where
        individual U^(t) refinements degrade strong base clusterings.

        Returns: Hard cluster assignments from spectral clustering on S.
        """
        from sklearn.cluster import SpectralClustering
        from scipy.sparse import issparse

        if self.S is None:
            raise ValueError("Model must be fitted first")

        S_array = self.S.toarray() if issparse(self.S) else self.S

        # Ensure S is a valid affinity matrix
        S_affinity = np.maximum(S_array, 0)
        np.fill_diagonal(S_affinity, 1.0)
        # Symmetrize
        S_affinity = (S_affinity + S_affinity.T) / 2.0

        spec = SpectralClustering(
            n_clusters=self.n_clusters,
            affinity='precomputed',
            random_state=self.random_state,
            n_init=20
        )
        return spec.fit_predict(S_affinity)

    def get_latent_representation(self, X):
        """
        Get transformed feature space: X @ L
        """
        if self.L is None:
            raise ValueError("Model must be fitted first")
        return X @ self.L

    def get_base_clustering_assignments(self, t):
        """
        Get refined cluster assignments for base clustering t.
        """
        if t >= len(self.U_list):
            raise ValueError(f"Invalid base clustering index {t}")
        return np.argmax(self.U_list[t], axis=1)

    def save_model(self, filepath):
        """Save learned model: L, all U^(t), V^(t), S, parameters."""
        model_data = {
            'L': self.L.tolist(),
            'U_list': [U.tolist() for U in self.U_list],
            'V_list': [V.tolist() for V in self.V_list],
            'S': self.S.tolist() if isinstance(self.S, np.ndarray) else self.S,
            'n_clusters': int(self.n_clusters),
            'n_base_clusterings': int(self.n_base),
            'alpha': float(self.alpha),
            'beta': float(self.beta),
            'objective_history': self.objective_history
        }

        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=2)

        print(f"✓ Model saved to {filepath}")

    def load_model(self, filepath):
        """Load previously trained model."""
        with open(filepath, 'r') as f:
            model_data = json.load(f)

        self.L = np.array(model_data['L'])
        self.U_list = [np.array(U) for U in model_data['U_list']]
        self.V_list = [np.array(V) for V in model_data['V_list']]
        self.S = np.array(model_data['S'])
        self.n_clusters = model_data['n_clusters']
        self.n_base = model_data['n_base_clusterings']
        self.alpha = model_data['alpha']
        self.beta = model_data['beta']
        self.objective_history = model_data['objective_history']

        print(f"✓ Model loaded from {filepath}")
        return self


def main():
    """Example: Run DSSCE optimization on synthetic data."""

    co_assoc_path = os.path.join("BaseClusterings", "co_association_matrix.npz")

    if not os.path.exists(co_assoc_path):
        print(f"Error: {co_assoc_path} not found!")
        return

    S_sparse = load_npz(co_assoc_path)
    S = S_sparse.toarray()

    n_samples = S.shape[0]
    n_clusters = 10
    T = 4  # Number of base clusterings

    print(f"Loaded co-association matrix: {S.shape}")

    # Create/load feature data
    X = np.random.randn(n_samples, 100)

    # Load predictions from T base clusterings
    predictions_list = []
    for t in range(T):
        preds_path = os.path.join("BaseClusterings", f"unified_{t}.json")
        if os.path.exists(preds_path):
            with open(preds_path) as f:
                data = json.load(f)
                predictions_list.append(data['predicted_labels'])
        else:
            predictions_list.append(np.random.randint(0, n_clusters, n_samples))

    predictions = np.array(predictions_list)

    # Run DSSCE
    optimizer = DSSCEOptimizer(
        n_clusters=n_clusters,
        n_base_clusterings=T,
        alpha=0.1,
        beta=1.0,
        max_iterations=80,
        tolerance=0.01
    )

    optimizer.fit(X, predictions, verbose=True)

    # Get final ensemble labels
    labels = optimizer.predict()
    print(f"\nFinal ensemble cluster distribution: {np.bincount(labels)}")

    # Save model
    model_path = os.path.join("BaseClusterings", "dssce_model.json")
    optimizer.save_model(model_path)


# Backward compatibility alias for existing imports.
SCCEOptimizer = DSSCEOptimizer


if __name__ == "__main__":
    main()
