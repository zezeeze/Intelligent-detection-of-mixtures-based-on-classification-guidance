"""Train and evaluate the classifier and two regressors, then generate Fig. S5.

Use the first workbook column for unique sample IDs, in the same order in each
pair. Spectral headers are wavelengths (nm). Concentrations retain their input
units. Prediction and error tables use one row per test ID and leave cells
blank when an analyte's reference concentration does not exceed EPSILON.

Set GRADIENT_SPEC_PATH and GRADIENT_REG_PATH to measured single-component
workbooks for panel C. Without them, panels A, B, D and E are still generated.
The interpretability folder contains the figure, the numerical profiles and
rank correlations in Interpretability.xlsx, and per-sample Signed_SHAP.csv.
"""

# ===================== 1. Imports =====================
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error,
    precision_recall_fscore_support, r2_score,
)
from scipy.signal import savgol_filter
from scipy.stats import spearmanr
from matplotlib.colors import LinearSegmentedColormap
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.gridspec as gridspec
import warnings
import joblib

warnings.filterwarnings('ignore')

# Display settings and device selection
np.set_printoptions(precision=5, suppress=True)
torch.set_printoptions(precision=5)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== 2. Configuration =====================
CONFIG = {
    "BATCH_SIZE": 32,
    "EPOCHS": 300,
    "LR": 1e-3,
    "TEST_SIZE": 0.2,
    "RANDOM_SEED": 42,
    "PATIENCE": 50,  # Stop after this many epochs without a validation improvement.

    # Column names in the concentration workbook
    "HMS_COLS": ["As", "Cr", "Pb"],
    "PFAS_COLS": ["PFBA", "PFOA", "PFOS"],

    "PREPROCESS_X": True,
    "X_MODE": "standard",

    "PREPROCESS_Y": True,
    # Scale the two groups of regression targets separately.
    "HMS_Y_MODE": "maxabs",  #
    "PFAS_Y_MODE": "maxabs",  #

    "SAVE_DIR": "./results",
    "EPSILON": 1e-4,

    # Post-training analysis (Fig. S5). No training or model selection uses these outputs.
    "INTERPRETABILITY": True,
    "BAND_WIDTH": 8,  # Consecutive wavelength positions per nonoverlapping band
    "SHAP_SAMPLES": 256,
    "SHAP_COALITIONS": 1024,  # Includes paired complements
    "CONCENTRATION_UNIT": "mg/L",  # Display only, no conversion
    # Optional measured data for panel C, with the same column layout as the main inputs.
    "GRADIENT_SPEC_PATH": "./gradient_absorbance.xlsx",
    "GRADIENT_REG_PATH": "./gradient_concentrations.xlsx",

    "SPEC_PATH": "./absorbance.xlsx",
    "REG_PATH": "./Concentration (Enhanced).xlsx"
}

os.makedirs(CONFIG["SAVE_DIR"], exist_ok=True)
print(f"Output directory: {CONFIG['SAVE_DIR']}")
print(f"Device: {DEVICE}")


# ===================== 3. Spectral dataset =====================
class SpecDataset(Dataset):
    def __init__(self, X, y_cls, y_hms, y_pfas):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_cls = torch.tensor(y_cls, dtype=torch.float32)
        self.y_hms = torch.tensor(y_hms, dtype=torch.float32)
        self.y_pfas = torch.tensor(y_pfas, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(-1), self.y_cls[idx], self.y_hms[idx], self.y_pfas[idx]


# ===================== 4. CNN-Transformer models with spectral reconstruction =====================
class SpectralExpertModel(nn.Module):
    def __init__(self, wave_num, out_dim, task="reg"):
        super().__init__()
        self.task = task
        self.wave_num = wave_num
        self.d_model = 128  # Features per wavelength

        # Four convolutional layers extract local spectral features.
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),

            # Third convolutional layer
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),

            # Fourth convolutional layer
            nn.Conv1d(128, self.d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(self.d_model),
            nn.GELU(),

            nn.Dropout(0.35)  # Regularize the deeper CNN.
        )

        # Learn positional embeddings and encode interactions across wavelengths.
        self.pos_emb = nn.Parameter(torch.randn(1, wave_num, self.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=8,
            dim_feedforward=256,  # Hidden dimension of the feedforward network
            batch_first=True,
            dropout=0.3
        )
        # Stack four Transformer encoder layers.
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        self.flatten = nn.Flatten()

        # Reduce the flattened features to a 64-dimensional representation.
        self.shared_mlp = nn.Sequential(
            nn.Linear(self.d_model * wave_num, 256),
            nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),

            # Intermediate fully connected layer
            nn.Linear(256, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2)
        )

        if self.task == "cls":
            self.head = nn.Sequential(nn.Linear(64, out_dim))
        else:
            self.head = nn.Sequential(nn.Linear(64, out_dim), nn.ReLU())
            # The bias-free linear decoder reconstructs the preprocessed spectrum.
            self.physics_decoder = nn.Linear(out_dim, wave_num, bias=False)

    def forward(self, x):
        # x shape: (Batch, 1, wave_num)
        x_perm = x.permute(0, 2, 1)
        feat = self.cnn(x_perm)
        feat = feat.permute(0, 2, 1)

        feat = feat + self.pos_emb
        feat = self.transformer(feat)

        feat_flat = self.flatten(feat)
        shared_feat = self.shared_mlp(feat_flat)
        pred = self.head(shared_feat)

        if self.task == "reg":
            x_recon = self.physics_decoder(pred)
            return pred, x_recon

        return pred


class LightweightSpectralExpertModel(nn.Module):
    """
    Lightweight CNN-Transformer for PFAS regression.
    The reconstruction loss encourages consistency with the input spectrum.
    """

    def __init__(self, wave_num, out_dim, task="reg"):
        super().__init__()
        self.task = task
        self.wave_num = wave_num

        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Dropout(0.1)
        )

        self.pos_emb = nn.Parameter(torch.randn(1, wave_num, 64))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=8, dim_feedforward=128, batch_first=True, dropout=0.3
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.flatten = nn.Flatten()
        self.shared_mlp = nn.Sequential(
            nn.Linear(64 * wave_num, 128),
            nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(0.2)
        )

        if self.task == "cls":
            self.head = nn.Sequential(nn.Linear(64, out_dim))
        else:
            self.head = nn.Sequential(nn.Linear(64, out_dim), nn.ReLU())
            # The bias-free linear decoder reconstructs the preprocessed spectrum.
            self.physics_decoder = nn.Linear(out_dim, wave_num, bias=False)

    def forward(self, x):
        x_perm = x.permute(0, 2, 1)
        feat = self.cnn(x_perm)
        feat = feat.permute(0, 2, 1)

        feat = feat + self.pos_emb
        feat = self.transformer(feat)

        feat_flat = self.flatten(feat)
        shared_feat = self.shared_mlp(feat_flat)
        pred = self.head(shared_feat)

        if self.task == "reg":
            x_recon = self.physics_decoder(pred)
            return pred, x_recon

        return pred


# ===================== 5. Data loading, splitting, and preprocessing =====================
def get_scaler(mode):
    if mode == "standard":
        return StandardScaler()
    elif mode == "minmax":
        return MinMaxScaler()
    elif mode == "maxabs":
        return MaxAbsScaler()  # Scale each feature by its maximum absolute training value.
    return None


def spectral_derivative(spectra):
    return savgol_filter(spectra, window_length=15, polyorder=2, deriv=1, axis=1)


def load_data_and_preprocess():
    print("\nLoading spectra and concentration labels and splitting the dataset...")

    spec_df = pd.read_excel(CONFIG["SPEC_PATH"], index_col=0)
    X = spectral_derivative(spec_df.values.astype(float))

    reg_df = pd.read_excel(CONFIG["REG_PATH"], header=0, index_col=0)
    if not spec_df.index.is_unique or spec_df.index.hasnans or not spec_df.index.equals(reg_df.index):
        raise ValueError("Spectra and concentrations need matching unique sample IDs in the same order.")

    hms_cols = CONFIG["HMS_COLS"]
    pfas_cols = CONFIG["PFAS_COLS"]
    all_cols = hms_cols + pfas_cols
    missing = [name for name in all_cols if name not in reg_df.columns]
    if missing:
        raise ValueError(f"Missing required concentration columns: {', '.join(missing)}")
    y_reg_all = reg_df[all_cols].to_numpy(dtype=float)
    if not np.isfinite(y_reg_all).all():
        raise ValueError("Concentration labels must be finite, with no missing values.")
    y_cls_all = (y_reg_all > CONFIG["EPSILON"]).astype(float)

    X_temp, X_test, y_cls_temp, y_cls_test, y_reg_temp, y_reg_test, _, test_ids = train_test_split(
        X, y_cls_all, y_reg_all, spec_df.index.to_numpy(),
        test_size=CONFIG["TEST_SIZE"], random_state=CONFIG["RANDOM_SEED"]
    )
    X_train, X_val, y_cls_train, y_cls_val, y_reg_train, y_reg_val = train_test_split(
        X_temp, y_cls_temp, y_reg_temp, test_size=0.2, random_state=CONFIG["RANDOM_SEED"]
    )

    y_reg_test_original = y_reg_test.copy()

    scaler_X = None
    if CONFIG["PREPROCESS_X"]:
        scaler_X = get_scaler(CONFIG["X_MODE"])
        X_train = scaler_X.fit_transform(X_train)
        X_val = scaler_X.transform(X_val)
        X_test = scaler_X.transform(X_test)

    num_hms = len(hms_cols)
    y_hms_train, y_hms_val, y_hms_test = y_reg_train[:, :num_hms], y_reg_val[:, :num_hms], y_reg_test[:, :num_hms]
    y_pfas_train, y_pfas_val, y_pfas_test = y_reg_train[:, num_hms:], y_reg_val[:, num_hms:], y_reg_test[:, num_hms:]

    scaler_hms, scaler_pfas = None, None
    if CONFIG["PREPROCESS_Y"]:
        # Preprocess heavy metal concentrations.
        if CONFIG["HMS_Y_MODE"] == "log":
            y_hms_train, y_hms_val, y_hms_test = np.log1p(y_hms_train), np.log1p(y_hms_val), np.log1p(y_hms_test)
        else:
            scaler_hms = get_scaler(CONFIG["HMS_Y_MODE"])
            y_hms_train = scaler_hms.fit_transform(y_hms_train)
            y_hms_val = scaler_hms.transform(y_hms_val)
            y_hms_test = scaler_hms.transform(y_hms_test)
        print(f"  - Heavy metal target scaling: {CONFIG['HMS_Y_MODE']}")

        # Preprocess PFAS concentrations.
        if CONFIG["PFAS_Y_MODE"] == "log":
            y_pfas_train, y_pfas_val, y_pfas_test = np.log1p(y_pfas_train), np.log1p(y_pfas_val), np.log1p(y_pfas_test)
        else:
            scaler_pfas = get_scaler(CONFIG["PFAS_Y_MODE"])
            y_pfas_train = scaler_pfas.fit_transform(y_pfas_train)
            y_pfas_val = scaler_pfas.transform(y_pfas_val)
            y_pfas_test = scaler_pfas.transform(y_pfas_test)
        print(f"  - PFAS target scaling: {CONFIG['PFAS_Y_MODE']}")

    train_set = SpecDataset(X_train, y_cls_train, y_hms_train, y_pfas_train)
    val_set = SpecDataset(X_val, y_cls_val, y_hms_val, y_pfas_val)
    test_set = SpecDataset(X_test, y_cls_test, y_hms_test, y_pfas_test)
    test_set.sample_ids = test_ids
    if CONFIG["INTERPRETABILITY"]:
        test_set.wavelengths = spec_df.columns.to_numpy(float)
        test_set.scaler_x = scaler_X
        # Zero on the standardized scale is the training-set mean, not the test mean.
        test_set.reference = np.zeros(X.shape[1]) if isinstance(scaler_X, StandardScaler) else X_train.mean(0)

    train_loader = DataLoader(train_set, batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    test_loader = DataLoader(test_set, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)

    # Save the fitted scalers alongside the model checkpoints.
    if scaler_X is not None:
        joblib.dump(scaler_X, os.path.join(CONFIG["SAVE_DIR"], 'scaler_X.pkl'))
    if scaler_hms is not None:
        joblib.dump(scaler_hms, os.path.join(CONFIG["SAVE_DIR"], 'scaler_hms.pkl'))
    if scaler_pfas is not None:
        joblib.dump(scaler_pfas, os.path.join(CONFIG["SAVE_DIR"], 'scaler_pfas.pkl'))
    return (train_loader, val_loader, test_loader, X.shape[1], hms_cols, pfas_cols,
            scaler_hms, scaler_pfas, y_cls_test, y_reg_test_original)


# ===================== 6. Independent training and spectral reconstruction loss =====================
def train_expert(model, train_loader, val_loader, epochs, task, target_idx=None, save_name="model.pth"):
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["LR"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)

    criterion_cls = nn.BCEWithLogitsLoss()
    # Use Smooth L1 loss for concentration prediction.
    criterion_reg = nn.SmoothL1Loss(beta=0.1)
    criterion_phys = nn.MSELoss()  # Spectral reconstruction error

    ALPHA_PHYSICS = 0.01  # Weight of the spectral reconstruction loss

    save_path = os.path.join(CONFIG["SAVE_DIR"], save_name)
    best_val_loss = None
    patience_counter = 0

    print(f"\nTraining {save_name} (task: {task})...")
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0

        for batch_X, batch_y_cls, batch_y_hms, batch_y_pfas in train_loader:
            batch_X = batch_X.to(DEVICE)

            if task == "cls":
                batch_y = batch_y_cls.to(DEVICE)
            elif task == "reg_hms":
                batch_y = batch_y_hms.to(DEVICE)
            elif task == "reg_pfas":
                batch_y = batch_y_pfas.to(DEVICE)

            optimizer.zero_grad()

            if task == "cls":
                out = model(batch_X)
                loss = criterion_cls(out, batch_y)
            else:
                # Predict scaled concentrations and reconstruct the spectrum.
                out, x_recon = model(batch_X)
                loss_data = criterion_reg(out, batch_y)
                # Compare the reconstruction with the preprocessed input spectrum.
                loss_phys = criterion_phys(x_recon, batch_X.squeeze(-1))
                # Combine concentration and spectral reconstruction losses.
                loss = loss_data + ALPHA_PHYSICS * loss_phys

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * batch_X.size(0)

        train_loss = total_train_loss / len(train_loader.dataset)

        # Evaluate on the validation set.
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y_cls, batch_y_hms, batch_y_pfas in val_loader:
                batch_X = batch_X.to(DEVICE)

                if task == "cls":
                    batch_y = batch_y_cls.to(DEVICE)
                    out = model(batch_X)
                    val_loss_batch = criterion_cls(out, batch_y)
                else:
                    if task == "reg_hms":
                        batch_y = batch_y_hms.to(DEVICE)
                    elif task == "reg_pfas":
                        batch_y = batch_y_pfas.to(DEVICE)

                    out, x_recon = model(batch_X)
                    loss_data = criterion_reg(out, batch_y)
                    loss_phys = criterion_phys(x_recon, batch_X.squeeze(-1))
                    val_loss_batch = loss_data + ALPHA_PHYSICS * loss_phys

                total_val_loss += val_loss_batch.item() * batch_X.size(0)

        val_loss = total_val_loss / len(val_loader.dataset)
        scheduler.step(val_loss)

        if (epoch + 1) % 1 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"  - Epoch [{epoch + 1:3d}/{epochs}] | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | LR: {current_lr:.6f}")

        if np.isfinite(val_loss) and (best_val_loss is None or val_loss < best_val_loss):
            torch.save(model.state_dict(), save_path)
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= CONFIG["PATIENCE"]:
            print(f"  - No improvement in validation loss for {CONFIG['PATIENCE']} epochs. Stopping at epoch {epoch + 1}.")
            break

    if best_val_loss is None:
        raise RuntimeError(
            f"No finite validation loss for {task} in this run. Refusing to load {save_name}."
        )
    print(f"  - Restoring the best weights from {save_name} (validation loss: {best_val_loss:.5f})")
    model.load_state_dict(torch.load(save_path))
    return model


# ===================== 7. Classification-guided inference and evaluation =====================
def inverse_transform_target(preds, scaler, mode):
    if mode == "log":
        return np.expm1(preds)
    elif scaler is not None:
        return scaler.inverse_transform(preds)
    return preds


def evaluate_pipeline(model_cls, model_hms, model_pfas, test_loader, hms_cols, pfas_cols,
                      scaler_hms, scaler_pfas, y_cls_test, y_reg_test_original, save_dir):
    print("\nEvaluating the classification-guided pipeline...")
    model_cls.eval()
    model_hms.eval()
    model_pfas.eval()

    all_cols = hms_cols + pfas_cols
    num_hms, num_pfas = len(hms_cols), len(pfas_cols)
    num_total = num_hms + num_pfas

    y_cls_pred_list = []
    y_reg_pred_processed_list = []

    with torch.no_grad():
        for batch_X, _, _, _ in test_loader:
            batch_X = batch_X.to(DEVICE)

            out_cls = model_cls(batch_X)
            pred_cls_binary = (torch.sigmoid(out_cls) > 0.5).int()
            y_cls_pred_list.extend(pred_cls_binary.cpu().numpy())

            batch_reg_pred = torch.zeros((batch_X.size(0), num_total)).to(DEVICE)

            hms_mask = pred_cls_binary[:, :num_hms].sum(dim=1) > 0
            if hms_mask.any():
                pred_hms, _ = model_hms(batch_X[hms_mask])
                batch_reg_pred[hms_mask, :num_hms] = pred_hms

            pfas_mask = pred_cls_binary[:, num_hms:].sum(dim=1) > 0
            if pfas_mask.any():
                pred_pfas, _ = model_pfas(batch_X[pfas_mask])
                batch_reg_pred[pfas_mask, num_hms:] = pred_pfas

            y_reg_pred_processed_list.extend(batch_reg_pred.cpu().numpy())

    y_cls_pred_final = np.array(y_cls_pred_list)
    y_reg_pred_processed = np.array(y_reg_pred_processed_list)

    y_reg_pred_hms_orig = inverse_transform_target(y_reg_pred_processed[:, :num_hms], scaler_hms, CONFIG["HMS_Y_MODE"])
    y_reg_pred_pfas_orig = inverse_transform_target(y_reg_pred_processed[:, num_hms:], scaler_pfas,
                                                    CONFIG["PFAS_Y_MODE"])

    y_reg_pred_original = np.hstack([y_reg_pred_hms_orig, y_reg_pred_pfas_orig])
    y_reg_pred_original = np.maximum(y_reg_pred_original, 0.0)

    y_reg_pred_filtered = y_reg_pred_original * y_cls_pred_final

    print("\n------ Classification metrics ------")
    print(f"  - Exact match accuracy: {accuracy_score(y_cls_test, y_cls_pred_final):.5f}")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_cls_test, y_cls_pred_final, average=None, zero_division=0
    )
    classification = pd.DataFrame({
        "Accuracy": (y_cls_test == y_cls_pred_final).mean(axis=0),
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }, index=pd.Index(all_cols, name="Analyte"))
    classification.loc["Macro average"] = classification.mean(axis=0)
    print(classification.to_string(float_format=lambda value: f"{value:.5f}"))
    classification.to_csv(
        os.path.join(save_dir, "test_classification_metrics.csv"), encoding="utf-8-sig"
    )

    print("\n------ Regression metrics ------")
    # Keep one row per test sample. Missing cells mean the reference was not positive.
    sample_index = pd.Index(test_loader.dataset.sample_ids, name="Sample_ID")
    pred_result_df = pd.DataFrame(index=sample_index)
    rel_error_df = pd.DataFrame(index=sample_index)
    r2_scores, rmse_scores, mae_scores = [], [], []

    for i, name in enumerate(all_cols):
        # Reference and predicted concentrations in the original units
        y_true_all = y_reg_test_original[:, i]
        y_pred_all = y_reg_pred_filtered[:, i]

        # ===============================
        # Select reference-positive samples for this analyte.
        # ===============================
        mask = y_true_all > CONFIG["EPSILON"]

        y_true = y_true_all[mask]
        y_pred = y_pred_all[mask]

        # ===============================
        # Absolute relative error (%)
        # ===============================
        re = np.abs(y_true - y_pred) / y_true * 100

        # ===============================
        # Regression metrics
        # ===============================
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)

        r2_scores.append(r2)
        rmse_scores.append(rmse)
        mae_scores.append(mae)

        print(f"  - [{name:6s}]: R2={r2:.5f} | RMSE={rmse:.5f} | MAE={mae:.5f}")

        # Place each positive pair at its original sample ID, including zero predictions.
        pred_result_df.loc[mask, f"True_{name}"] = y_true
        pred_result_df.loc[mask, f"Pre_{name}"] = y_pred
        rel_error_df.loc[mask, f"{name}_RE(%)"] = re

    # Export predictions and errors in separate files.
    pred_csv_path = os.path.join(save_dir, "test_concentration_predictions.csv")
    pred_result_df.to_csv(pred_csv_path, encoding="utf-8-sig")
    print(f"Predictions saved to {pred_csv_path}")

    # Write the error table to an Excel workbook.
    re_xlsx_path = os.path.join(save_dir, "test_relative_errors.xlsx")
    rel_error_df.to_excel(re_xlsx_path)
    print(f"Relative errors saved to {re_xlsx_path}")

    # ===================== Relative error boxplots =====================
    print("\nPlotting relative errors...")
    fig_box = plt.figure(figsize=(10, 6))
    # Use a symmetric log scale to display large errors without obscuring the boxes.
    sns.boxplot(data=rel_error_df, palette="Set2", showfliers=True)
    plt.title("Absolute relative error by analyte", fontsize=15, fontweight='bold')
    plt.ylabel("Absolute relative error (%)", fontsize=12)
    plt.yscale('symlog')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    save_box_path = os.path.join(save_dir, "relative_error_boxplots.png")
    fig_box.savefig(save_box_path, dpi=300, bbox_inches="tight")
    plt.close(fig_box)
    print(f"Relative error boxplots saved to {save_box_path}")

    # ===================== Predicted versus reference concentrations =====================
    n_cols = 2
    n_rows = (num_total + 1) // 2
    fig, gs = plt.figure(figsize=(n_cols * 6, n_rows * 5)), gridspec.GridSpec(n_rows, n_cols)
    fig.suptitle("Predicted versus reference concentrations", fontsize=16, fontweight='bold', y=1.02)

    for i, name in enumerate(all_cols):
        ax = fig.add_subplot(gs[i])
        # Match the regression metrics and retain zero predictions for missed detections.
        mask = y_reg_test_original[:, i] > CONFIG["EPSILON"]
        y_true = y_reg_test_original[mask, i]
        y_pred = y_reg_pred_filtered[mask, i]
        ax.scatter(y_true, y_pred, alpha=0.6, s=25, color=sns.color_palette("Set1")[i % 7], edgecolors='k',
                   linewidth=0.5)

        min_v, max_v = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=2, label="1:1 line")

        metrics_text = f"$R^2$: {r2_scores[i]:.4f}\nRMSE: {rmse_scores[i]:.4f}\nMAE: {mae_scores[i]:.4f}"
        ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=12, verticalalignment='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.5'))
        ax.set_title(f"{name}", fontsize=14)
        ax.set_xlabel("Reference concentration", fontsize=11)
        ax.set_ylabel("Predicted concentration", fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "concentration_scatter_plots.png"), dpi=300, bbox_inches="tight")
    print("Concentration scatter plots saved.")

    # ===================== Classification confusion matrices =====================
    print("\nPlotting confusion matrices...")
    n_cols_cm = 3
    n_rows_cm = (num_total + 2) // 3
    fig_cm = plt.figure(figsize=(n_cols_cm * 4, n_rows_cm * 3.5))
    fig_cm.suptitle("Classification confusion matrices", fontsize=16, fontweight='bold', y=1.05)
    gs_cm = gridspec.GridSpec(n_rows_cm, n_cols_cm, figure=fig_cm)

    for i, name in enumerate(all_cols):
        ax = fig_cm.add_subplot(gs_cm[i])
        cm = confusion_matrix(y_cls_test[:, i], y_cls_pred_final[:, i])

        if cm.shape != (2, 2):
            new_cm = np.zeros((2, 2), dtype=int)
            unique_true = np.unique(y_cls_test[:, i])
            for idx, val in enumerate(unique_true):
                if val == 0:
                    new_cm[0, 0] = cm[idx, 0] if cm.shape == (1, 1) else cm[idx, 0]
                if val == 1:
                    new_cm[1, 1] = cm[0, 0] if (cm.shape == (1, 1) and unique_true[0] == 1) else (
                        cm[idx, 1] if cm.shape[1] > 1 else 0)
            cm = new_cm

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False, annot_kws={"size": 13})
        ax.set_title(f"{name}", fontsize=13)
        ax.set_xlabel("Predicted class (0 = absent, 1 = present)", fontsize=11)
        ax.set_ylabel("Reference class (0 = absent, 1 = present)", fontsize=11)
        ax.set_xticks([0.5, 1.5])
        ax.set_yticks([0.5, 1.5])
        ax.set_xticklabels(['0', '1'])
        ax.set_yticklabels(['0', '1'])

    fig_cm.tight_layout()
    save_cm_path = os.path.join(save_dir, "classification_confusion_matrices.png")
    fig_cm.savefig(save_cm_path, dpi=300, bbox_inches="tight")
    print(f"Confusion matrices saved to {save_cm_path}")
    plt.close(fig_cm)


# ===================== 8. Spectral interpretability (Fig. S5) =====================
def grouped_kernel_shap(predict, X, base, reference, band_index):
    """Sample paired coalitions from the Shapley kernel with a fixed reference.

    Sampling the size with probability proportional to 1 / (s * (M - s))
    and then a uniform subset of that size incorporates the kernel weights.
    The empty and full coalitions are equality constraints, not sampled rows.
    """
    m = int(band_index[-1]) + 1
    k = CONFIG["SHAP_COALITIONS"]
    n = min(len(X), CONFIG["SHAP_SAMPLES"])
    if m < 2 or n < 1 or k % 2 or k < 2 * (m - 1):
        raise ValueError("Need at least two bands, one sample and enough paired coalitions.")
    rng = np.random.default_rng(CONFIG["RANDOM_SEED"])
    idx = rng.choice(len(X), n, replace=False)
    sizes = np.arange(1, m)
    weights = 1.0 / (sizes * (m - sizes))
    null = predict(reference.expand(min(len(X), CONFIG["BATCH_SIZE"]), -1).contiguous())[0]
    phi = np.empty((n, m, base.shape[1]), dtype=float)
    for j, i in enumerate(idx):
        s = rng.choice(sizes, size=k // 2, p=weights / weights.sum())
        subsets = rng.random((k // 2, m)).argsort(1).argsort(1) < s[:, None]
        mask = np.stack([subsets, ~subsets], axis=1).reshape(k, m)
        keep = torch.as_tensor(mask[:, band_index], device=X.device)
        outputs = predict(torch.where(keep, X[int(i)], reference))
        # Eliminate the last coefficient to enforce sum(phi) = f(x) - f(reference).
        design = mask.astype(float)
        last = design[:, -1:]
        delta = base[i] - null
        beta, _, rank, _ = np.linalg.lstsq(
            design[:, :-1] - last, outputs - null - last * delta, rcond=None
        )
        if rank != m - 1:
            raise ValueError("Rank-deficient KernelSHAP design. Increase SHAP_COALITIONS.")
        phi[j, :-1] = beta
        phi[j, -1] = delta - beta.sum(axis=0)
        if (j + 1) % 16 == 0 or j + 1 == n:
            print(f"  KernelSHAP: {j + 1}/{n}", flush=True)
    np.testing.assert_allclose(phi.sum(1) + null, base[idx], rtol=1e-8, atol=1e-9)
    return idx, phi, null


def measured_band_response(names, wavelengths, bands, scaler_x):
    """Panel C uses separate measured single-analyte series, never model predictions."""
    spec, labels = Path(CONFIG["GRADIENT_SPEC_PATH"]), Path(CONFIG["GRADIENT_REG_PATH"])
    if not spec.is_file() and not labels.is_file():
        print("Fig. S5C omitted: no measured gradient workbooks supplied.")
        return None
    if not spec.is_file() or not labels.is_file():
        raise FileNotFoundError("Panel C requires both measured gradient workbooks.")
    a = pd.read_excel(spec, index_col=0)
    c = pd.read_excel(labels, index_col=0)[names]
    if not a.index.is_unique or not a.index.equals(c.index):
        raise ValueError("The two gradient workbooks must have matching, unique sample IDs.")
    if not np.array_equal(a.columns.to_numpy(float), wavelengths):
        raise ValueError("Measured gradient and model wavelengths must match.")
    conc = c.to_numpy(float)
    if not np.isfinite(conc).all() or (conc < 0).any() or not ((conc > 0).sum(1) == 1).all():
        raise ValueError("Each gradient row must contain a single positive analyte.")
    derivative = spectral_derivative(a.to_numpy(float))
    if scaler_x is not None:
        derivative = scaler_x.transform(derivative)
    slopes = []
    for name in names:
        v = c[name].to_numpy(float)
        use = v > 0
        if np.unique(v[use]).size < 2:
            raise ValueError(f"Need at least two distinct positive concentrations for {name}.")
        slopes.append(np.polyfit(v[use], derivative[use], 1)[0])
    magnitude = np.abs(np.column_stack(slopes))
    return normalize_profiles(np.stack([magnitude[b].mean(0) for b in bands]))


def normalize_profiles(values):
    maxima = values.max(axis=0)
    return np.divide(values, maxima, out=np.zeros_like(values), where=maxima > 0)


@torch.inference_mode()
def interpret_spectra(models, test_set, scalers, names, save_dir):
    """Occlude the full test set. Compare both methods on the same random subset."""
    classifier, hms, pfas = (model.eval() for model in models)
    scaler_hms, scaler_pfas = scalers
    wave = test_set.wavelengths
    width = CONFIG["BAND_WIDTH"]
    if width < 1 or len(wave) <= width or not np.isfinite(wave).all() or (np.diff(wave) <= 0).any():
        raise ValueError("Expected increasing numeric wavelength headers and at least two bands.")
    bands = [slice(i, min(i + width, len(wave))) for i in range(0, len(wave), width)]
    band_index = np.arange(len(wave)) // width
    measured = measured_band_response(names, wave, bands, test_set.scaler_x)
    X = test_set.X.to(DEVICE)
    n = len(names)
    h = sum(name in CONFIG["HMS_COLS"] for name in names)
    reference = X.new_tensor(test_set.reference).reshape(1, -1)

    def predict(x):
        # All regression outputs are explained BEFORE classification gating.
        parts = []
        for batch in x.unsqueeze(-1).split(CONFIG["BATCH_SIZE"]):
            parts.append(torch.cat((classifier(batch).sigmoid(), hms(batch)[0], pfas(batch)[0]), dim=1))
        output = torch.cat(parts).cpu().numpy().astype(float)
        output[:, n:n+h] = inverse_transform_target(output[:, n:n+h], scaler_hms, CONFIG["HMS_Y_MODE"])
        output[:, n+h:] = inverse_transform_target(output[:, n+h:], scaler_pfas, CONFIG["PFAS_Y_MODE"])
        if not np.isfinite(output).all():
            raise ValueError("Non-finite output encountered during interpretation.")
        return output

    print(f"Interpreting {len(X)} test spectra across {len(bands)} bands.", flush=True)
    base = predict(X)
    changes = np.empty((len(bands), *base.shape))
    for j, band in enumerate(bands):
        masked = X.clone()
        masked[:, band] = reference[:, band]
        changes[j] = np.abs(predict(masked) - base)
        if (j + 1) % 5 == 0 or j + 1 == len(bands):
            print(f"  Occlusion: {j + 1}/{len(bands)}", flush=True)
    idx, phi, null = grouped_kernel_shap(predict, X, base, reference, band_index)
    # Report probability changes in percentage points, concentrations in the input unit.
    scale = np.repeat([100.0, 1.0], len(names))
    full = changes.mean(axis=1) * scale
    matched = changes[:, idx].mean(axis=1) * scale
    signed = phi * scale
    shap = np.abs(signed).mean(axis=0)
    write_interpretation(Path(save_dir) / "interpretability", names, test_set.sample_ids,
                         wave, bands, full, measured, matched, shap, idx, signed,
                         null * scale, base[idx] * scale)


def write_interpretation(dest, names, ids, wave, bands, full, measured, matched, shap,
                         idx, signed, null, outputs):
    """Save the values behind each panel, signed attributions and sample-level checks."""
    dest.mkdir(parents=True, exist_ok=True)
    limits = [(wave[b.start], wave[b.stop - 1]) for b in bands]
    labels = [f"{lo:g}-{hi:g}" for lo, hi in limits]
    centers = np.array([wave[b].mean() for b in bands])
    coordinates = pd.DataFrame({
        "Start_nm": [x[0] for x in limits], "End_nm": [x[1] for x in limits], "Center_nm": centers
    })
    n = len(names)
    tasks = ["Probability"] * n + ["Regression"] * n
    units = ["percentage points"] * n + [CONFIG["CONCENTRATION_UNIT"]] * n

    def correlations(x, y):
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            return np.nan  # Constant profiles have no rank correlation.
        return spearmanr(x, y)[0]

    def top_band(values):
        return labels[values.argmax()] if np.ptp(values) else None

    rho = np.array([correlations(x, y) for x, y in zip(matched.T, shap.T)])
    medians = [np.nanmedian(r) if np.isfinite(r).any() else np.nan for r in (rho[:n], rho[n:])]
    agreement = pd.DataFrame({
        "Task": tasks, "Target": names * 2, "Unit": units,
        "Full_occlusion_nm": [top_band(x) for x in full.T],
        "Matched_occlusion_nm": [top_band(x) for x in matched.T],
        "KernelSHAP_nm": [top_band(x) for x in shap.T],
        "Spearman_rho_matched": rho,
    })
    summary = pd.DataFrame({
        "Task": ["Probability", "Regression"], "Median_Spearman_rho": medians,
        "Test_samples": len(ids), "Matched_samples": len(idx), "Bands": len(bands),
        "Band_width_points": CONFIG["BAND_WIDTH"], "Coalitions_per_sample": CONFIG["SHAP_COALITIONS"],
        "Sampling_seed": CONFIG["RANDOM_SEED"], "Panel_C_included": measured is not None,
    })
    sheets = {"Summary": summary, "Agreement": agreement}
    for title, values in (("A_Probability_pp", full[:, :n]), ("B_Regression", full[:, n:]),
                          ("C_Relative_slope", measured)):
        if values is not None:
            sheets[title] = pd.concat([coordinates, pd.DataFrame(values, columns=names)], axis=1)

    # D and E use precisely the same sample IDs for both methods. Normalize for plotting only.
    signed_columns = {"Sample_ID": ids[idx]}
    check = {"Sample_ID": ids[idx]}
    for k, panel in enumerate(("D_Probability_pp", "E_Regression")):
        curves = {}
        for j, name in enumerate(names):
            i = k * n + j
            curves[f"{name}_Occlusion"] = matched[:, i]
            curves[f"{name}_KernelSHAP"] = shap[:, i]
            key = f"{tasks[i]}_{name}"
            check[key + "_reference"] = null[i]
            check[key + "_output"] = outputs[:, i]
            for band, label in enumerate(labels):
                signed_columns[f"{key}_{label}"] = signed[:, band, i]
        sheets[panel] = pd.concat([coordinates, pd.DataFrame(curves)], axis=1)
    sheets["Matched_outputs"] = pd.DataFrame(check)
    # Signed probability attributions, reference values and outputs are on a 0-100 scale.
    pd.DataFrame(signed_columns).to_csv(dest / "Signed_SHAP.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(dest / "Interpretability.xlsx", engine="openpyxl") as writer:
        for title, table in sheets.items():
            table.to_excel(writer, sheet_name=title, index=False, freeze_panes=(1, 1))
            ws = writer.sheets[title]
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                ws.column_dimensions[cell.column_letter].width = max(18, len(str(cell.value)) + 4)

    print(agreement.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Median Spearman rho: probability {medians[0]:.3f}, regression {medians[1]:.3f}")
    plot_interpretation(dest, names, centers, full, measured, matched, shap, rho)
    print(f"Interpretability results saved to {dest}")


def plot_interpretation(dest, names, centers, full, measured, matched, shap, rho):
    """Draw the full-test sensitivity maps and matched-sample profiles separately."""
    n = len(names)
    palettes = [
        ["#f5f6fa", "#d4d6eb", "#9b9fd3", "#615fa9", "#332965"],
        ["#f2f7f7", "#b6dedc", "#51b6b0", "#147986", "#08385a"],
        ["#fcf6ee", "#f8daac", "#eda85a", "#c35726", "#7b261d"],
    ]
    unit = CONFIG["CONCENTRATION_UNIT"]
    panels = [("A", "Detection probability", "Percentage points", full[:, :n]),
              ("B", "Concentration before classification gating", unit, full[:, n:])]
    if measured is not None:
        panels.append(("C", "Measured single-component response", "Relative slope", measured))
    ink = "#182c3a"
    rows = len(panels)
    height = 1.65 * rows + 0.79 * n + 1.05
    with plt.rc_context({"font.size": 8, "axes.linewidth": 0.6, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "pdf.fonttype": 42, "axes.edgecolor": "#8799a3"}):
        fig = plt.figure(figsize=(7.3, height), facecolor="white")
        # All positions are in inches from the top-left of the page.
        def axes(x, y, w, h):
            return fig.add_axes([x / 7.3, 1 - (y + h) / height, w / 7.3, h / height])

        def label(x, y, message, **kwargs):
            fig.text(x / 7.3, 1 - y / height, message, va="center", **kwargs)

        tick_step = max(1, round(len(centers) / 7))
        ticks = np.r_[np.arange(0, len(centers) - tick_step, tick_step), len(centers) - 1]
        for j, (letter, title, unit_label, values) in enumerate(panels):
            top = 1.65 * j
            label(0.05, top + 0.14, letter, fontsize=11, weight="bold")
            label(0.57, top + 0.14, title, fontsize=9)
            ax = axes(0.57, top + 0.29, 5.74, 1.12)
            cmap = LinearSegmentedColormap.from_list(letter, palettes[j], N=512)
            # Round the upper limit up without clipping results from a new training run.
            peak = values.max() or 1.0
            if letter == "C":
                upper = 1.0
            else:
                step = 10.0 ** np.floor(np.log10(peak))
                if peak / step < 5:
                    step /= 2
                upper = np.ceil(peak / step) * step
            image = ax.imshow(values.T, aspect="auto", interpolation="nearest", cmap=cmap,
                              vmin=0, vmax=upper)
            ax.set(yticks=np.arange(n), yticklabels=names, xticks=ticks,
                   xticklabels=[f"{centers[t]:g}" for t in ticks])
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=2, pad=2)
            cb = fig.colorbar(image, cax=axes(6.48, top + 0.29, 0.12, 1.12),
                              ticks=np.linspace(0, upper, 3 if letter == "C" else 4))
            cb.ax.tick_params(length=2, labelsize=7, pad=2)
            label(7.17, top + 0.85, unit_label, ha="center", rotation=90, fontsize=7.5)
        ax.set_xlabel("Band center (nm)", labelpad=2)

        oc, ks = normalize_profiles(matched), normalize_profiles(shap)
        start = 1.65 * rows + 0.38
        for k, title in enumerate(("Detection probability", "Predicted concentration before gating")):
            x = 0.56 + 3.61 * k
            label(x - 0.51, start, "DE"[k], fontsize=11, weight="bold")
            label(x, start, title, fontsize=9)
            label(x - 0.43, start + 0.79 * n / 2 + 0.17, "Relative importance",
                  ha="center", rotation=90)
            for j, name in enumerate(names):
                i = k * n + j
                y = start + 0.25 + j * 0.79
                label(x, y, name, weight="bold")
                r = f"{rho[i]:.2f}" if np.isfinite(rho[i]) else "n/a"
                label(x + 2.98, y, f"Spearman ρ = {r}", ha="right", color="#475b67")
                ax = axes(x, y + 0.10, 2.98, 0.52)
                ax.axhline(0.5, color="#dbe1e3", lw=0.5, zorder=0)
                ax.plot(centers, oc[:, i], color="#146389", lw=1, label="Occlusion")
                ax.plot(centers, ks[:, i], color="#c05220", lw=1, ls="--", label="KernelSHAP")
                ax.set(ylim=(0, 1.08), yticks=[0, 1], xlim=(centers[0], centers[-1]))
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(length=2, pad=2, labelbottom=j == n - 1)
                if j == n - 1:
                    ax.set_xlabel("Band center (nm)", labelpad=2)
        handles, titles = ax.get_legend_handles_labels()
        fig.legend(handles, titles, loc="lower center", ncol=2, frameon=False, handlelength=3)
        for suffix in ("png", "pdf"):
            fig.savefig(dest / f"Fig_S5.{suffix}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    try:
        (train_loader, val_loader, test_loader, wave_num, hms_cols, pfas_cols,
         scaler_hms, scaler_pfas, y_cls_test, y_reg_test_original) = load_data_and_preprocess()

        # Initialize three independent models using the number of wavelengths.
        model_cls = SpectralExpertModel(wave_num, len(hms_cols) + len(pfas_cols), task="cls").to(DEVICE)
        model_hms = SpectralExpertModel(wave_num, len(hms_cols), task="reg").to(DEVICE)

        # Regression mode enables the reconstruction decoder in the lightweight model.
        model_pfas = LightweightSpectralExpertModel(wave_num, len(pfas_cols), task="reg").to(DEVICE)

        # Train the classifier and the two regressors independently.
        train_expert(model_cls, train_loader, val_loader, CONFIG["EPOCHS"], task="cls", save_name="Model_Cls.pth")
        train_expert(model_hms, train_loader, val_loader, CONFIG["EPOCHS"], task="reg_hms", save_name="Model_HMS.pth")
        train_expert(model_pfas, train_loader, val_loader, CONFIG["EPOCHS"], task="reg_pfas",
                     save_name="Model_PFAs.pth")

        # Evaluate on the held-out test set.
        evaluate_pipeline(model_cls, model_hms, model_pfas, test_loader,
                          hms_cols, pfas_cols, scaler_hms, scaler_pfas,
                          y_cls_test, y_reg_test_original, CONFIG["SAVE_DIR"])

        if CONFIG["INTERPRETABILITY"]:
            interpret_spectra((model_cls, model_hms, model_pfas), test_loader.dataset,
                              (scaler_hms, scaler_pfas), hms_cols + pfas_cols, CONFIG["SAVE_DIR"])

    except Exception as e:
        print(f"\nError: {str(e)}")
        raise
