# SpectralExpertPINN

Companion code for *Deep Learning for Rapid Analysis of PFAS-Heavy Metal Mixtures in Industrial Wastewater*.

[`model.py`](model.py) trains three independent CNN–Transformer networks on UV–Vis spectra. A multilabel classifier estimates the presence of six analytes. Two regressors predict their concentrations, one for As, Cr and Pb and one for PFBA, PFOA and PFOS. The script uses the final hyperparameters from the study. It does not repeat the grid search or five-fold cross-validation.

## Run the model

Run all commands from the repository root in a Python environment with PyTorch installed. The script uses CUDA when available and otherwise runs on the CPU.

```bash
python -m pip install torch numpy pandas scipy scikit-learn matplotlib seaborn openpyxl joblib
```

### 1. Combine the four absorbance workbooks

Each workbook contains 4,425 samples with 296 wavelengths from 190 to 780 nm at 2 nm intervals. The four files contain different samples with the same wavelength columns. Run this Python snippet once to stack the rows, check the sample IDs against the concentration workbook and write `absorbance.xlsx`.

```python
from pathlib import Path
import numpy as np
import pandas as pd

parts = [Path(f"Absorbance (Enhanced)_part{i:02d}.xlsx") for i in range(1, 5)]
spectra = pd.concat(
    [pd.read_excel(p, index_col=0) for p in parts], verify_integrity=True
)
labels = pd.read_excel("Concentration (Enhanced).xlsx", index_col=0)
assert spectra.shape == (17700, 296)
assert list(spectra.columns) == list(range(190, 781, 2))
assert labels.shape == (17700, 6)
assert set(labels.columns) == {"As", "Cr", "Pb", "PFBA", "PFOA", "PFOS"}
assert labels.index.is_unique and not labels.index.hasnans
assert spectra.index.equals(labels.index)
assert np.isfinite(spectra.to_numpy()).all() and np.isfinite(labels.to_numpy()).all()
spectra.to_excel("absorbance.xlsx", engine="openpyxl")
```

### 2. Train and evaluate

```bash
python model.py
```

The default paths in `CONFIG` match the files above. To use another dataset, edit `SPEC_PATH`, `REG_PATH` and `SAVE_DIR`. Keep sample IDs in the first column and samples in the same order in both files. The script selects analytes by column name and pairs spectra and concentrations by row position. Run the ID checks above when replacing the workbooks.

Use a separate output directory for each experiment to keep earlier checkpoints and results.

## Training and inference

- **Split.** Two random splits with seed 42 produce 11,328 training, 2,832 validation and 3,540 test samples. The seed fixes the split. Training can vary across runs.
- **Preprocessing.** The script computes a first derivative along each spectrum with a 15-point, second-order Savitzky–Golay filter. It fits the spectral standardizer and both target scalers on training samples only.
- **Classification.** A reference concentration greater than `1e-4` defines a positive label. Training uses binary cross-entropy with logits. A sigmoid probability above 0.5 gives a positive prediction.
- **Regression.** Each regressor uses a bias-free linear decoder to reconstruct the preprocessed spectrum from its three scaled concentration predictions. The loss is Smooth L1 (β = 0.1) plus 0.01 times the mean squared reconstruction error.
- **Model selection.** Each network trains for up to 300 epochs with Adam, an initial learning rate of 0.001 and a batch size of 32. Training stops after 50 epochs without improvement in validation loss. The script restores the best validation checkpoint for each network.
- **Inference.** A positive prediction for any analyte in a group activates its regressor. After inverse scaling, the script sets concentrations to zero for individual analytes classified as absent.

## Results

The console reports exact-match accuracy, per-analyte accuracy, R², RMSE and MAE. Each regression metric and its scatter plot use the same reference-positive samples, including missed detections with a predicted concentration of zero. The test set comes from the supplied enhanced dataset. Results for independently measured wastewater samples require a separate evaluation.

The default output directory is `results/`.

| Files | Contents |
| --- | --- |
| `Model_Cls.pth`, `Model_HMS.pth`, `Model_PFAs.pth` | Best validation checkpoints |
| `scaler_X.pkl`, `scaler_hms.pkl`, `scaler_pfas.pkl` | Fitted spectral and concentration scalers |
| `test_concentration_predictions.csv` | Reference and predicted concentrations by analyte |
| `test_relative_errors.xlsx` | Absolute relative errors in percent |
| `concentration_scatter_plots.png`, `classification_confusion_matrices.png`, `relative_error_boxplots.png` | Evaluation figures |

**Reading the exported tables.** Each analyte has its own reference-positive subset. The `Row` column indexes entries within each subset and cannot be used to match sample IDs across analytes. The current wide-format tables take their length from the first analyte (As). With the supplied split this truncates the last 34 Pb entries in both tables and the error boxplot. The console metrics and concentration scatter plots use all 2,527 reference-positive Pb samples.

## Citation

If you use this code or data, please cite the associated study, *Deep Learning for Rapid Analysis of PFAS-Heavy Metal Mixtures in Industrial Wastewater*.
