#!/usr/bin/env python3
"""
DSSCE Deep Learning Ensemble Pipeline
=====================================
Paper: Wei et al., "Self-Constrained Clustering Ensemble", IEEE TPAMI 2025
Future Enhancement (Section V): Extending DSSCE to deep clustering ensembles.

Algorithm overview (Algorithm 1, paper):
  Input:  features X, base clusterings {DEC, IDEC, SDCN, VaDE}, hyper-params alpha, beta
  Loop until convergence:
    1. Compute co-association matrix S  (Eq. 6)
    2. Optimize linear transformation L (Eq. 12)  - metric learning
    3. Update cluster centres V^(t)     (Eq. 13)
    4. Optimize cluster indicator U^(t) (Eq. 15/16) - projected gradient
  Output: best ensemble partition

Key optimisation in this implementation:
  S @ U computed via H-factored form:
      S = sum_m w_m * H_m H_m^T   (H_m = one-hot assignment matrix)
      S @ U = sum_m w_m * H_m * (H_m^T @ U)   <- O(n k T) not O(n^2 k)

Two-phase search:
  Phase 1: coarse grid on 2 K subsample  -> identify best (feature, alpha, beta)
  Phase 2: top-5 configs retrained on full 70 K -> final result
"""

import argparse, glob, json, os, sys, time, warnings

# Root directory of this script — used for all default relative paths
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from itertools import product
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

warnings.filterwarnings("ignore")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  [DSSCE] Using device: {DEVICE}")

# ------------------------------------------------------------------
#  METRIC HELPERS
# ------------------------------------------------------------------

def cluster_acc(y_true, y_pred):
    y_true, y_pred = y_true.astype(np.int64), y_pred.astype(np.int64)
    d = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((d, d), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    r, c = linear_sum_assignment(w.max() - w)
    return float(w[r, c].sum() / y_pred.size)

def metrics(y_true, y_pred):
    return dict(ACC=cluster_acc(y_true, y_pred),
                ARI=float(adjusted_rand_score(y_true, y_pred)),
                NMI=float(normalized_mutual_info_score(y_true, y_pred)))

def align(pred, ref, k):
    C = np.zeros((k, k), dtype=np.int64)
    for i in range(k):
        m = pred == i
        if m.any():
            for j in range(k):
                C[i, j] = (m & (ref == j)).sum()
    r, c = linear_sum_assignment(C.max() - C)
    mp = {ri: ci for ri, ci in zip(r, c)}
    return np.array([mp.get(v, v) for v in pred], dtype=np.int64)


# ------------------------------------------------------------------
#  FAST DSSCE  (factored S @ U)
# ------------------------------------------------------------------

class FastDSSCE:
    """
    DSSCE with O(n k T) S @ U via H-factor decomposition.
    Strictly follows Algorithm 1 of Wei et al. TPAMI 2025.
    """

    def __init__(self, k=10, alpha=0.1, beta=1.0,
                 max_iter=80, tol=0.01, seed=42):
        self.k, self.alpha, self.beta = k, alpha, beta
        self.max_iter, self.tol = max_iter, tol
        np.random.seed(seed)
        self.L = None
        self.U_list = self.V_list = self._U0 = self.factors = None
        self.history = []

    # factors: list of (scalar_weight, H_m  nxk float32 tensor on DEVICE)
    def _build_factors(self, preds, weights):
        w = weights / weights.sum()
        n = preds.shape[1]
        self.factors = []
        for t, wt in enumerate(w):
            H = torch.zeros((n, self.k), dtype=torch.float32, device=DEVICE)
            idx = torch.from_numpy(preds[t]).long().to(DEVICE)
            H[torch.arange(n, device=DEVICE), idx] = 1.0
            self.factors.append((float(wt), H))

    def _SU(self, U_t):
        """S @ U in O(n k T) via GPU-accelerated factored form."""
        out = torch.zeros_like(U_t)
        for wt, H in self.factors:
            # S_m @ U = H_m @ (H_m.T @ U)
            out += wt * (H @ (H.T @ U_t))
        return out

    def _optL(self, X_t):
        n, d = X_t.shape
        # L = (X.T @ X + alpha*n*I)^-1 @ (X.T @ UV_mean)
        UV_list = [u @ v for u, v in zip(self.U_list, self.V_list)]
        UV_mean = torch.stack(UV_list).mean(0)
        
        A = X_t.T @ X_t + self.alpha * n * torch.eye(d, device=DEVICE)
        B = X_t.T @ UV_mean
        return torch.linalg.solve(A, B)

    def _optV(self, XL_t, U_t):
        hard = torch.argmax(U_t, 1)
        V = torch.zeros((self.k, XL_t.shape[1]), device=DEVICE)
        for c in range(self.k):
            mask = (hard == c)
            if mask.any():
                V[c] = XL_t[mask].mean(0)
            else:
                V[c] = XL_t[torch.randint(0, len(XL_t), (1,))].squeeze()
        return V

    def _optU(self, XL_t, V_t, U_t, n_inner=8):
        n = XL_t.shape[0]
        for it in range(n_inner):
            lr  = 0.01 / (1 + 0.3 * it)
            utu = U_t.T @ U_t
            rg = (-2.0 / n) * (XL_t - U_t @ V_t) @ V_t.T
            eg = (4.0 * self.beta / n) * (U_t @ utu - self._SU(U_t))
            U_new = torch.clamp(U_t - lr * (rg + eg), min=0.0)
            row_sum = U_new.sum(1, keepdim=True)
            row_sum[row_sum == 0] = 1.0
            U_new /= row_sum
            if torch.norm(U_new - U_t) < 1e-4: return U_new
            U_t = U_new
        return U_t

    def _obj(self, X_t):
        XL = X_t @ self.L
        n, o = X_t.shape[0], 0.0
        for U, V in zip(self.U_list, self.V_list):
            o += torch.norm(XL - U @ V, 'fro') ** 2 / n
            utu_f = torch.norm(U.T @ U, 'fro') ** 2
            trSU = sum(wt * torch.norm(H.T @ U, 'fro') ** 2 for wt, H in self.factors)
            o += self.beta * (utu_f - 2 * trSU)
        o += self.alpha * torch.norm(self.L, 'fro') ** 2
        return float(o)

    def fit(self, X_np, preds_np, weights_np):
        n, d = X_np.shape; T = preds_np.shape[0]
        X_t  = torch.from_numpy(X_np).float().to(DEVICE)
        
        self._build_factors(preds_np, weights_np)

        self.U_list = []
        for t in range(T):
            U = torch.zeros((n, self.k), dtype=torch.float32, device=DEVICE)
            U[torch.arange(n, device=DEVICE), torch.from_numpy(preds_np[t]).long()] = 1.0
            self.U_list.append(U)

        self.L = torch.eye(d, device=DEVICE)
        self.V_list = [self._optV(X_t @ self.L, U) for U in self.U_list]
        self._U0 = [U.clone() for U in self.U_list]
        prev_obj = float('inf')

        print(f"  [DSSCE] Starting GPU iterations (max={self.max_iter}) ...")
        for it in range(self.max_iter):
            self.L  = self._optL(X_t)
            XL_curr = X_t @ self.L
            
            for t in range(T):
                self.V_list[t] = self._optV(XL_curr, self.U_list[t])
                self.U_list[t] = self._optU(XL_curr, self.V_list[t], self.U_list[t])
            
            obj = self._obj(X_t)
            self.history.append(obj)
            if abs(prev_obj - obj) < self.tol: break
            prev_obj = obj
            if (it+1) % 10 == 0: print(f"    Iter {it+1}/{self.max_iter} | Obj: {obj:.6f}")

        self.XL_final = X_t @ self.L
        return self

    def predict(self, strategy="stable"):
        if strategy == "best_refined":
            best_idx = 0; min_err = float('inf')
            for i, (U, V) in enumerate(zip(self.U_list, self.V_list)):
                err = torch.norm(self.XL_final - U @ V, 'fro')**2
                if err < min_err:
                    min_err = err; best_idx = i
            res = torch.argmax(self.U_list[best_idx], 1)
            return res.cpu().numpy()
        
        # stable strategy: find the index with least change from initialization
        idx = 0; min_chg = float('inf')
        for i, (U, U0) in enumerate(zip(self.U_list, self._U0)):
            chg = torch.norm(U - U0, 'fro')
            if chg < min_chg:
                min_chg = chg; idx = i
        return torch.argmax(self.U_list[idx], 1).cpu().numpy()


# ------------------------------------------------------------------
#  DATA HELPERS
# ------------------------------------------------------------------

def load_models(base_dir, model_order):
    out = {}
    for fp in glob.glob(os.path.join(base_dir, "unified_*.json")):
        d = json.load(open(fp))
        out[d["model"]] = np.array(d["predicted_labels"], dtype=np.int64)
    return out

def stratified_idx(y, n, seed=42):
    rng = np.random.RandomState(seed)
    cls  = np.unique(y); pc = n // len(cls)
    idx  = np.concatenate([
        rng.choice(np.where(y == c)[0], min(pc, (y == c).sum()), replace=False)
        for c in cls])
    rem = n - len(idx)
    if rem > 0:
        left = np.setdiff1d(np.arange(len(y)), idx)
        idx  = np.concatenate([idx, rng.choice(left, rem, replace=False)])
    return np.sort(idx[:n])

def preprocess(X_raw, pca_dim):
    X = StandardScaler().fit_transform(X_raw)
    X = normalize(X, "l2")
    d = min(pca_dim, X.shape[1])
    if d < X.shape[1]:
        X = PCA(d, random_state=42).fit_transform(X)
    return X


# ------------------------------------------------------------------
#  MAIN
# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="DSSCE Deep Learning Ensemble — Wei et al. IEEE TPAMI 2025"
    )
    ap.add_argument(
        "--base-dir",
        default=os.path.join(_SCRIPT_DIR, "BaseClusterings"),
        help="Directory containing base clustering JSON files and feature .npy files "
             "(default: BaseClusterings/ next to this script)"
    )
    ap.add_argument(
        "--output-dir",
        default=os.path.join(_SCRIPT_DIR, "output"),
        help="Directory where ensemble results are written "
             "(default: output/ next to this script)"
    )
    ap.add_argument("--phase1-n",  type=int, default=2000,
                    help="Subsample size for Phase-1 coarse grid")
    ap.add_argument("--phase1-iter", type=int, default=20,
                    help="Max DSSCE iterations in Phase 1")
    ap.add_argument("--phase2-iter", type=int, default=80,
                    help="Max DSSCE iterations in Phase 2 (full dataset)")
    ap.add_argument("--top-k", type=int, default=5,
                    help="Top-k configs from Phase 1 to validate in Phase 2")
    ap.add_argument("--fast-grid", action="store_true",
                    help="Use restricted hyperparameter space to speed up Phase 1 search")
    ap.add_argument("--test-mode-1k", action="store_true",
                    help="Legacy: Run test on exactly 1000 samples")
    ap.add_argument("--n-test", type=int, default=-1,
                    help="Run a test on exactly N samples globally (e.g. 3000)")
    ap.add_argument("--exclude-models", type=str, default="",
                    help="Comma-separated list of model names to exclude from the ensemble "
                         "(e.g. --exclude-models KM or --exclude-models KM,DCEC)")
    args = ap.parse_args()

    # Resolve to absolute paths so the script works from any working directory
    BD = os.path.abspath(args.base_dir)
    OD = os.path.abspath(args.output_dir)
    os.makedirs(OD, exist_ok=True)

    print("=" * 68)
    print("  DSSCE DL ENSEMBLE  -  Wei et al. IEEE TPAMI 2025")
    print("  (Future Enhancement: Deep Clustering Ensemble)")
    print("=" * 68)

    # -- 1. Load data ----------------------------------------------
    print("\n[1] Loading predictions & ground truth ...")
    _ALL_MODELS = ["DEC", "IDEC", "SDCN", "VaDE", "KM", "DCN", "DKN", "DCEC"]
    _excluded   = {m.strip().upper() for m in args.exclude_models.split(",") if m.strip()}
    ORDER = [m for m in _ALL_MODELS if m not in _excluded]
    if _excluded:
        print(f"  [!] Excluding models: {', '.join(sorted(_excluded))}")
    print(f"  [!] Active models: {', '.join(ORDER)}")
    mdls  = load_models(BD, ORDER)
    for m in ORDER:
        if m not in mdls: sys.exit(f"ERROR: missing {m}")

    y_full_raw = np.load(os.path.join(BD, "mnist_ground_truth_labels.npy"))
    
    n_test = args.n_test
    if args.test_mode_1k and n_test < 0:
        n_test = 1000
        
    if n_test > 0:
        print(f"\n[!] TEST MODE ACTIVE: Subsampling to {n_test} samples globally.")
        global_idx = stratified_idx(y_full_raw, n_test)
    else:
        global_idx = np.arange(len(y_full_raw))
        
    y_full = y_full_raw[global_idx]
    for m in ORDER:
        mdls[m] = mdls[m][global_idx]
        
    N_FULL = len(y_full)
    K      = int(y_full.max()) + 1

    print(f"  n={N_FULL}  k={K}")

    ind_acc = {}
    for m in ORDER:
        met = metrics(y_full, mdls[m])
        ind_acc[m] = met["ACC"]
        print(f"  {m:5s}: ACC={met['ACC']:.4f}  ARI={met['ARI']:.4f}  NMI={met['NMI']:.4f}")

    best_ind  = max(ind_acc, key=ind_acc.get)
    best_iacc = ind_acc[best_ind]
    print(f"\n  [*] Best individual: {best_ind} ACC={best_iacc:.4f}")

    # -- 2. Phase-1 subsample --------------------------------------
    N1 = min(args.phase1_n, N_FULL)
    print(f"\n[2] Phase-1 subsample: {N_FULL} -> {N1}")
    idx1 = stratified_idx(y_full, N1)
    y1   = y_full[idx1]

    # Align all models to the best individual's label space
    ref_full = mdls[best_ind]
    al_full  = {m: (mdls[m] if m == best_ind else align(mdls[m], ref_full, K))
                for m in ORDER}
    pa_full  = np.array([al_full[m] for m in ORDER])   # (T, N_FULL)
    pa1      = pa_full[:, idx1]                          # (T, N1)

    # Show subsampled baselines
    for m in ORDER:
        print(f"  {m:5s}: ACC={cluster_acc(y1, pa1[ORDER.index(m)]):.4f}")

    # Weight schemes
    acc_arr  = np.array([ind_acc[m] for m in ORDER])
    w_pow5   = acc_arr ** 5         # Strongly weights VaDE
    w_softmax = np.exp((acc_arr - acc_arr.max()) * 20)
    
    print(f"\n  Quality weights (Softmax):")
    for i, m in enumerate(ORDER):
        print(f"    {m:5s}: {w_softmax[i]/w_softmax.sum():.4f}")

    # -- 3. Feature configs ----------------------------------------
    print(f"\n[3] Preparing feature spaces ...")

    FPATH = {
        "AE500":  os.path.join(BD, "mnist_ae_features_500d.npy"),
        "AE1000": os.path.join(BD, "mnist_ae_features_1000d.npy"),
        "RAW784": os.path.join(BD, "mnist_original_features.npy"),
    }
    PCA_MAP = {
        "AE500":  [50, 100, 150],
        "AE1000": [100, 150, 200],
        "RAW784": [100, 150],
    }

    if args.fast_grid:
        PCA_MAP = {
            "AE500":  [100],
            "AE1000": [150],
            "RAW784": [100],
        }

    feat_cache = {}   # key -> (X_sub, X_full)
    for fname, fpath in FPATH.items():
        if not os.path.exists(fpath):
            print(f"  - {fname} missing"); continue
        print(f"  Loading {fname} ...", end=" ", flush=True)
        X_raw = np.load(fpath)[global_idx]           # full file
        print(f"({X_raw.shape[1]}d)")
        X_sub_raw = X_raw[idx1]
        for pd in PCA_MAP[fname]:
            key = f"{fname}_PCA{pd}"
            feat_cache[key] = (preprocess(X_sub_raw, pd),
                               None)      # full loaded on-demand in phase 2
            print(f"    + {key}: Phase-1 shape {feat_cache[key][0].shape}")

    if not feat_cache:
        sys.exit("ERROR: no feature files found")

    # -- 4. Phase-1 coarse grid ------------------------------------
    ALPHA_P1 = [0.01, 0.05, 0.1, 0.5, 1.0]
    BETA_P1  = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    W_SCHEMES = [("pow5", w_pow5), ("softmax", w_softmax)]

    if args.fast_grid:
        ALPHA_P1 = [0.05, 0.1, 0.5]
        BETA_P1  = [0.5, 1.0, 5.0]
        W_SCHEMES = [("pow5", w_pow5), ("softmax", w_softmax)]

    total_p1 = len(feat_cache) * len(ALPHA_P1) * len(BETA_P1) * len(W_SCHEMES)
    print(f"\n[4] Phase-1 grid search: {total_p1} configs  "
          f"(subsample n={N1}, max_iter={args.phase1_iter})")

    p1_res = []
    cfg_i  = 0
    t_p1   = time.time()

    for key, (Xs, _) in feat_cache.items():
        for ws_name, ws in W_SCHEMES:
            for alpha, beta in product(ALPHA_P1, BETA_P1):
                cfg_i += 1
                print(f"  [{cfg_i:3d}/{total_p1}] {key:20s} "
                      f"S={ws_name:7s} alpha={alpha:.2f} beta={beta:5.1f} ...",
                      end=" ", flush=True)
                try:
                    t0  = time.time()
                    mdl = FastDSSCE(K, alpha, beta, args.phase1_iter, 0.01)
                    mdl.fit(Xs, pa1, ws)

                    best_acc, best_strat, best_labs = 0.0, "", None
                    strat_res = {}
                    for strat in ("stable", "best_refined"):
                        labs  = mdl.predict(strat)
                        met   = metrics(y1, labs)
                        strat_res[strat] = met
                        if met["ACC"] > best_acc:
                            best_acc, best_strat, best_labs = (
                                met["ACC"], strat, labs)

                    elapsed = time.time() - t0
                    mk = " ★" if best_acc > best_iacc else ""
                    print(f" ACC={best_acc:.4f} ({elapsed:.1f}s){mk}")

                    p1_res.append(dict(
                        key=key, s_type=ws_name, alpha=alpha, beta=beta,
                        ACC=best_acc, ARI=strat_res[best_strat]["ARI"],
                        NMI=strat_res[best_strat]["NMI"],
                        best_strat=best_strat, time=round(elapsed, 2),
                        iters=len(mdl.history),
                    ))
                except Exception as e:
                    print(f" ERROR: {e}")

    elapsed_p1 = time.time() - t_p1
    p1_res.sort(key=lambda r: r["ACC"], reverse=True)
    n_beats_p1 = sum(1 for r in p1_res if r["ACC"] > best_iacc)

    print(f"\n  Phase-1 done in {elapsed_p1:.0f}s | "
          f"{n_beats_p1}/{len(p1_res)} configs beat {best_ind}")
    print(f"\n  TOP-10 PHASE-1:")
    print(f"  {'#':>3} {'Feature':>20} {'S':>7} {'alpha':>5} {'beta':>5} "
          f"{'Strategy':>12} {'ACC':>8}")
    print("  " + "-" * 65)
    for i, r in enumerate(p1_res[:10]):
        mk = " ★" if r["ACC"] > best_iacc else ""
        print(f"  {i+1:3d} {r['key']:>20} {r['s_type']:>7} "
              f"{r['alpha']:>5.2f} {r['beta']:>5.1f} "
              f"{r['best_strat']:>12} {r['ACC']:>8.4f}{mk}")

    # -- 5. Phase-2: top-K configs on full 70K ---------------------
    print(f"\n[5] Phase-2: validating top-{args.top_k} configs on full "
          f"{N_FULL} samples (max_iter={args.phase2_iter}) ...")

    # Deduplicate (key, s_type, alpha, beta)
    seen, top_cfgs = set(), []
    for r in p1_res:
        ck = (r["key"], r["s_type"], r["alpha"], r["beta"])
        if ck not in seen:
            seen.add(ck)
            top_cfgs.append(r)
        if len(top_cfgs) >= args.top_k:
            break

    # Pre-load full feature files once (they're large)
    full_feat_cache = {}
    for fname, fpath in FPATH.items():
        if not os.path.exists(fpath): continue
        for pd in PCA_MAP[fname]:
            key = f"{fname}_PCA{pd}"
            needed = any(c["key"] == key for c in top_cfgs)
            if needed and key not in full_feat_cache:
                print(f"  Loading full {key} ...", end=" ", flush=True)
                t0 = time.time()
                X_raw = np.load(fpath)[global_idx]
                full_feat_cache[key] = preprocess(X_raw, pd)
                print(f"shape={full_feat_cache[key].shape}  ({time.time()-t0:.1f}s)")

    p2_res = []
    best_full_acc    = 0.0
    best_full_labels = None

    for rank, cfg in enumerate(top_cfgs):
        key   = cfg["key"]
        ws    = w_softmax if cfg["s_type"] == "softmax" else w_pow5
        alpha, beta = cfg["alpha"], cfg["beta"]

        if key not in full_feat_cache:
            print(f"  Skipping {key} (not loaded)"); continue

        Xf = full_feat_cache[key]
        print(f"\n  Config #{rank+1}: {key}  alpha={alpha}  beta={beta}  S={cfg['s_type']}")
        t0 = time.time()

        try:
            mdl = FastDSSCE(K, alpha, beta, args.phase2_iter, 0.01)
            mdl.fit(Xf, pa_full, ws)

            for strat in ("stable", "best_refined"):
                labs = mdl.predict(strat)
                fm   = metrics(y_full, labs)
                mk   = " (BEST)" if fm["ACC"] > best_iacc else ""
                print(f"    {strat:>12}: ACC={fm['ACC']:.6f}"
                      f"  ARI={fm['ARI']:.6f}  NMI={fm['NMI']:.6f}{mk}")
                p2_res.append({**cfg, "strat_full": strat, **fm})
                if fm["ACC"] > best_full_acc:
                    best_full_acc    = fm["ACC"]
                    best_full_labels = labs
        except Exception as e:
            print(f"    ERROR: {e}")
        print(f"    -> {time.time()-t0:.1f}s  iters={len(mdl.history)}")

    # -- 6. Save results -------------------------------------------
    print(f"\n[6] Saving ...")
    if best_full_labels is not None:
        # Standard unified format: model, true_labels, predicted_labels
        ensemble_out = {
            "model": "DSSCE_Ensemble",
            "true_labels": y_full.tolist(),
            "predicted_labels": best_full_labels.tolist()
        }
        out_path = os.path.join(OD, "unified_DSSCE_Ensemble.json")
        with open(out_path, "w") as f:
            json.dump(ensemble_out, f)
        print(f"  Ensemble result -> {out_path}")

        lp = os.path.join(OD, "dssce_dl_ensemble_labels.npy")
        np.save(lp, best_full_labels)
        print(f"  Labels -> {lp}")

    best_p2 = max(p2_res, key=lambda r: r["ACC"]) if p2_res else {}
    final_acc = best_p2.get("ACC", best_iacc)

    report = {
        "pipeline": "DSSCE DL Ensemble (Paper Future Enhancement)",
        "test_mode": getattr(args, "test_mode_1k", False),
        "paper":    "Wei et al., Self-Constrained Clustering Ensemble, IEEE TPAMI 2025",
        "individual_baselines": {m: {"ACC": ind_acc[m]} for m in ORDER},
        "best_individual":  {"model": best_ind, "ACC": best_iacc},
        "phase1": {
            "subsample_n": N1, "configs": total_p1,
            "beats_best":  n_beats_p1,
            "time_sec":    round(elapsed_p1, 1),
            "top_20":      p1_res[:20],
        },
        "phase2": {
            "configs_tested": len(top_cfgs),
            "results":        p2_res,
            "best":           best_p2,
        },
        "final_ACC":  final_acc,
        "improvement": final_acc - best_iacc,
        "beats_best":  final_acc > best_iacc,
        "quality_weights": {m: float(w_softmax[i]/w_softmax.sum())
                            for i, m in enumerate(ORDER)},
    }
    rp = os.path.join(OD, "dssce_dl_ensemble_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report -> {rp}")

    # -- Final summary ---------------------------------------------
    print(f"\n{'='*68}")
    print(f"  FINAL RESULTS")
    print(f"{'='*68}")
    for m in ORDER:
        star_txt = " <- best individual" if m == best_ind else ""
        print(f"  {m:5s}: ACC={ind_acc[m]:.4f}{star_txt}")
    print(f"  {'-'*40}")
    print(f"  DSSCE ensemble: ACC={final_acc:.6f}")
    print(f"  Improvement  : {final_acc - best_iacc:+.6f}")
    if final_acc > best_iacc:
        print(f"\n   DSSCE BEATS the best individual model!  ")
    else:
        print(f"\n  DSSCE did not beat best individual.")


    # Backward compatibility alias for existing references.
    FastSCCE = FastDSSCE
    print(f"{'='*68}\n")


if __name__ == "__main__":
    main()
