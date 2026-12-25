# ===================== 1. Imports =====================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error, mean_absolute_error, \
    confusion_matrix
from scipy.signal import savgol_filter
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


def load_data_and_preprocess():
    print("\nLoading spectra and concentration labels and splitting the dataset...")

    spec_df = pd.read_excel(CONFIG["SPEC_PATH"], index_col=0)
    X = savgol_filter(spec_df.values.astype(float), window_length=15, polyorder=2, deriv=1, axis=1)

    reg_df = pd.read_excel(CONFIG["REG_PATH"], header=0, index_col=0)

    hms_cols = [c for c in CONFIG["HMS_COLS"] if c in reg_df.columns]
    pfas_cols = [c for c in CONFIG["PFAS_COLS"] if c in reg_df.columns]

    all_cols = hms_cols + pfas_cols
    y_reg_all = reg_df[all_cols].values.astype(float)
    y_cls_all = (y_reg_all > CONFIG["EPSILON"]).astype(float)

    X_temp, X_test, y_cls_temp, y_cls_test, y_reg_temp, y_reg_test = train_test_split(
        X, y_cls_all, y_reg_all, test_size=CONFIG["TEST_SIZE"], random_state=CONFIG["RANDOM_SEED"]
    )
    X_train, X_val, y_cls_train, y_cls_val, y_reg_train, y_reg_val = train_test_split(
        X_temp, y_cls_temp, y_reg_temp, test_size=0.2, random_state=CONFIG["RANDOM_SEED"]
    )

    y_reg_test_original = y_reg_test.copy()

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

    train_loader = DataLoader(train_set, batch_size=CONFIG["BATCH_SIZE"], shuffle=True)
    val_loader = DataLoader(val_set, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)
    test_loader = DataLoader(test_set, batch_size=CONFIG["BATCH_SIZE"], shuffle=False)

    # Save the fitted scalers alongside the model checkpoints.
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
    best_val_loss = float('inf')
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1

        if patience_counter >= CONFIG["PATIENCE"]:
            print(f"  - No improvement in validation loss for {CONFIG['PATIENCE']} epochs. Stopping at epoch {epoch + 1}.")
            break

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
    for i, name in enumerate(all_cols):
        print(f"    * [{name:6s}]: Acc = {accuracy_score(y_cls_test[:, i], y_cls_pred_final[:, i]):.5f}")

    print("\n------ Regression metrics ------")
    pred_result_df = pd.DataFrame()
    rel_error_df = pd.DataFrame()  # Absolute relative errors by analyte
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
        re = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-6) * 100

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

        # Store reference-positive pairs for each analyte separately.
        pred_result_df[f"True_{name}"] = pd.Series(y_true)
        pred_result_df[f"Pre_{name}"] = pd.Series(y_pred)

        rel_error_df[f"{name}_RE(%)"] = pd.Series(re)

    # Export predictions and errors in separate files.
    pred_csv_path = os.path.join(save_dir, "test_concentration_predictions.csv")
    pred_result_df.to_csv(pred_csv_path, index_label="Row", encoding="utf-8-sig")
    print(f"Predictions saved to {pred_csv_path}")

    # Write the error table to an Excel workbook.
    re_xlsx_path = os.path.join(save_dir, "test_relative_errors.xlsx")
    rel_error_df.to_excel(re_xlsx_path, index_label="Row")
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

    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback

        traceback.print_exc()
