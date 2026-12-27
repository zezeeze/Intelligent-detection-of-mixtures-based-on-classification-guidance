# SpectralExpertPINN

Companion code for *Deep Learning for Rapid Analysis of PFAS-Heavy Metal Mixtures in Industrial Wastewater*.

[`model.py`](model.py) trains three independent CNN–Transformer networks on UV–Vis spectra. A multilabel classifier estimates the presence of six analytes. Two regressors predict their concentrations, one for As, Cr and Pb and one for PFBA, PFOA and PFOS. The script uses the final hyperparameters selected by five-fold cross-validation and grid search. It evaluates the trained models on the held-out test set and runs band occlusion and grouped KernelSHAP by default.

## Supplied dataset

The four absorbance workbooks and `Concentration (Enhanced).xlsx` contain 17,700 simulated spectra and their concentration labels in mg/L. Each row corresponds to one sample. The number of analytes with a reference concentration above `1e-4` determines the component count.

| Components per sample | 1 | 2 | 3 | 4 | 5 | 6 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Samples | 200 | 3,000 | 3,000 | 3,000 | 3,500 | 5,000 | 17,700 |

The 17,500 mixtures cover all 57 combinations of two to six analytes. The 200 simulated single-component samples are part of the modeling dataset. Fig. S5C uses a separate measured concentration series.

## Run the model

Run the commands from the repository root. The script uses CUDA when available and otherwise runs on the CPU. Grouped KernelSHAP is implemented in [`model.py`](model.py) using NumPy and PyTorch, so a separate `shap` installation is unnecessary.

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

### 2. Train, evaluate and explain the models

```bash
python model.py
```

The supplied files support training, evaluation and Fig. S5A, B, D and E after the merge. Set `INTERPRETABILITY` to `False` in `CONFIG` to skip the post-training analysis.

For another dataset, edit `SPEC_PATH`, `REG_PATH` and `SAVE_DIR`. Use matching unique sample IDs in the first column of both files, in the same order. Use increasing numeric wavelengths in nm as spectral column headers. `CONCENTRATION_UNIT` controls the display label only. The script preserves the input concentration scale.

Before splitting the dataset, the script checks the six required concentration columns (`As`, `Cr`, `Pb`, `PFBA`, `PFOA` and `PFOS`). It lists any missing columns and stops if a column is missing or a label is blank, nonnumeric or infinite.

Use a separate output directory for each experiment to keep earlier checkpoints and results.

## Training and inference

- **Split.** Two random splits with seed 42 produce 11,328 training, 2,832 validation and 3,540 test samples. The seed fixes the split and the KernelSHAP sampling. Each run trains new models. Network initialization and minibatch order can vary, so metrics and attribution values can differ from the published run.
- **Preprocessing.** The script computes a first derivative along each spectrum with a 15-point, second-order Savitzky–Golay filter. It fits the spectral standardizer and both target scalers on training samples only.
- **Classification.** A reference concentration greater than `1e-4` defines a positive label. Training uses binary cross-entropy with logits. A sigmoid probability above 0.5 gives a positive prediction.
- **Regression.** Each regressor uses a bias-free linear decoder to reconstruct the preprocessed spectrum from its three scaled concentration predictions. The loss is Smooth L1 (β = 0.1) plus 0.01 times the mean squared reconstruction error.
- **Model selection.** Each network trains for up to 300 epochs with Adam, an initial learning rate of 0.001 and a batch size of 32. Training stops after 50 epochs without improvement in validation loss. Each network restores the checkpoint with the lowest finite validation loss from the current run. If a network never achieves a finite validation loss, the script stops with an error before loading any existing checkpoint for that network.
- **Inference.** A positive prediction for any analyte in a group activates its regressor. After inverse scaling, the script sets concentrations to zero for individual analytes classified as absent.

## Spectral interpretability (Fig. S5)

The analysis runs after model selection with the best validation weights. The 296 wavelengths form 37 nonoverlapping bands of eight consecutive points. Both methods use the training-set mean as the reference spectrum, which corresponds to zero after standardization.

| Panels | Analysis | Samples |
| --- | --- | --- |
| A and B | Occlude one band at a time and average absolute changes in detection probability and predicted concentration before classification gating. | All 3,540 test spectra |
| C | Estimate wavelength-wise slopes of standardized first derivatives against concentration. Average absolute slopes within each band and normalize each analyte's profile by its maximum. | Optional measured single-component series |
| D and E | Compare mean absolute grouped KernelSHAP values with occlusion on the same subset. Compute Spearman's ρ across the 37 bands for each analyte and task. | 256 test spectra sampled without replacement using seed 42 |

For each selected spectrum, the script samples 512 subsets of bands from the Shapley kernel and pairs each with its complement (`SHAP_COALITIONS = 1024`). A constrained least-squares fit ensures that the signed contributions sum to the difference between the sample and reference predictions. The curves in D and E are normalized separately for display. The workbook retains the unnormalized magnitudes.

### Optional measured inputs for panel C

The repository does not include the two measured gradient workbooks. To add panel C, supply both files below or change `GRADIENT_SPEC_PATH` and `GRADIENT_REG_PATH`.

| File | Required columns after the sample ID |
| --- | --- |
| `gradient_absorbance.xlsx` | The same wavelength columns in the same order as `absorbance.xlsx` |
| `gradient_concentrations.xlsx` | As, Cr, Pb, PFBA, PFOA and PFOS, with exactly one positive concentration per row and zeros elsewhere |

Use matching unique IDs in the same order and at least two distinct positive concentrations per analyte. If both files are absent, the script skips only panel C. Supplying just one file raises a pairing error. The script never substitutes simulated rows for measured gradients.

## Results

**Classification.** The console and CSV report accuracy, precision, recall and F1-score for each analyte across the full test set. The macro average is the unweighted mean of the six analyte values for each metric. Values are reported on a 0–1 scale. Undefined precision, recall or F1-score is set to zero. The console also reports exact-match accuracy, the fraction of test samples for which all six labels are correct.

**Regression.** The console reports R², RMSE and MAE. For each analyte, these metrics, the scatter plot and absolute relative errors use the same samples with reference concentrations above `1e-4`. Absolute relative error is computed as `100 × |reference − prediction| / reference`. A missed detection has a predicted concentration of zero and an absolute relative error of 100%.

The test set comes from the supplied enhanced dataset. Results for independently measured wastewater samples require a separate evaluation.

The default output directory is `results/`.

| Files | Contents |
| --- | --- |
| `Model_Cls.pth`, `Model_HMS.pth`, `Model_PFAs.pth` | Best validation checkpoints |
| `scaler_X.pkl`, `scaler_hms.pkl`, `scaler_pfas.pkl` | Fitted spectral and concentration scalers |
| `test_classification_metrics.csv` | Per-analyte accuracy, precision, recall and F1-score with a macro-average row |
| `test_concentration_predictions.csv` | Reference and predicted concentrations by analyte |
| `test_relative_errors.xlsx` | Absolute relative errors in percent |
| `concentration_scatter_plots.png`, `classification_confusion_matrices.png`, `relative_error_boxplots.png` | Evaluation figures |

**Reading the concentration and relative error tables.** Both tables preserve one row per test `Sample_ID`. Each analyte has its own reference-positive subset. Blank cells indicate that the reference concentration was at or below the threshold. A zero prediction for a reference-positive sample remains in the tables, regression metrics and plots. The default split retains all 2,493 As, 2,463 Cr, 2,527 Pb, 2,486 PFBA, 2,467 PFOA and 2,471 PFOS reference-positive records.

The script writes the following files to `results/interpretability/` when interpretation is enabled.

| Files | Contents |
| --- | --- |
| `Fig_S5.png`, `Fig_S5.pdf` | Occlusion heatmaps, optional measured response and method comparison curves |
| `Interpretability.xlsx` | Analysis settings, median and per-analyte Spearman correlations, band profiles, selected sample IDs and reference and sample outputs |
| `Signed_SHAP.csv` | Signed contributions for each selected sample, task, analyte and wavelength band |

Probability changes and signed probability attributions are in percentage points. Concentration changes and attributions use the input concentration unit. For each sample and output, adding the signed band contributions to the reference value recovers the corresponding prediction in the `Matched_outputs` sheet.

## Citation

If you use this code or data, please cite the associated study, *Deep Learning for Rapid Analysis of PFAS-Heavy Metal Mixtures in Industrial Wastewater*.
