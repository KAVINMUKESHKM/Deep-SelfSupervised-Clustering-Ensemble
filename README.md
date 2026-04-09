# Deep Self supervised clustering ensemble

Deep Self supervised clustering ensemble (DSSCE) is a flexible framework for combining multiple clustering outputs into a consensus partition. It is designed for robust ensembling across diverse base models and datasets.

## 🚀 Key Features
- **Ensemble Optimization**: Combines base clustering outputs into a single consensus solution.
- **Model Flexibility**: Supports multiple clustering pipelines and feature sources.
- **Metric Learning**: Learns a transformed representation to improve consensus quality.
- **Portability**: Self-resolving path logic; works out-of-the-box in any environment.

## 📁 Project Structure
- `run_scce_dl_ensemble.py`: Ensemble runner for deep clustering outputs.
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
```bash
python run_scce_dl_ensemble.py --exclude-models KM
```

For more details, please refer to the [USAGE_GUIDE.md](USAGE_GUIDE.md).

## 📊 References
Wei W, Wu J, Guo X, Yan J, Liang J. "Self-Constrained Clustering Ensemble." IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025.
