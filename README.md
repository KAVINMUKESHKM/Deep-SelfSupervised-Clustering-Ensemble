# Deep Self supervised clustering ensemble

Implementation of **Deep Self supervised clustering ensemble (DSSCE)** as a flexible framework for combining multiple clustering outputs into a consensus partition. This project follows the methodology described in the IEEE TPAMI 2025 paper by Wei et al.

## 🚀 Key Features
- **GPU Acceleration**: Optimized tensor-based ensemble optimization.
- **Deep Learning Integration**: Built-in support for ensembling DEC, IDEC, SDCN, and VaDE predictions.
- **Metric Learning**: Automated latent space transformation to resolve rank bottlenecks.
- **Portability**: Self-resolving path logic; works out-of-the-box in any environment.

## 📁 Project Structure
- `run_scce_dl_ensemble.py`: Optimized GPU suite for large-scale ensembles (e.g., MNIST 70k).
- `run_complete_pipeline.py`: General-purpose CPU pipeline for smaller datasets.
- `scce_clustering_optimization.py`: Core DSSCE algorithm implementation.
- `BaseClusterings/`: Standardized container for base model predictions.
- `USAGE_GUIDE.md`: Comprehensive guide for all scripts and parameters.

## 🛠️ Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Basic Run
To run the ensemble pipeline:
```bash
python run_scce_dl_ensemble.py --exclude-models KM
```

For more details, please refer to the [USAGE_GUIDE.md](USAGE_GUIDE.md).

## 📊 References
Wei W, Wu J, Guo X, Yan J, Liang J. "Self-Constrained Clustering Ensemble." IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025.
