import os
import glob
import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix, classification_report
import xgboost as xgb

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Locate CERN ColliderML Parquet files
cache_root = os.path.expanduser("~/.cache/colliderml/CERN__ColliderML-Release-1")

def load_channel_features(channel_name: str, label: int) -> pd.DataFrame:
    p_file = glob.glob(f"{cache_root}/{channel_name}_pu0_particles/**/*.parquet", recursive=True)[0]
    t_file = glob.glob(f"{cache_root}/{channel_name}_pu0_tracks/**/*.parquet", recursive=True)[0]

    df_p = pl.read_parquet(p_file)
    df_t = pl.read_parquet(t_file)

    rows = []
    for p_row, t_row in zip(df_p.iter_rows(named=True), df_t.iter_rows(named=True)):
        px = np.array(p_row["px"], dtype=np.float64)
        py = np.array(p_row["py"], dtype=np.float64)
        pz = np.array(p_row["pz"], dtype=np.float64)
        energy = np.array(p_row["energy"], dtype=np.float64)
        mass = np.array(p_row["mass"], dtype=np.float64)
        charge = np.array(p_row["charge"], dtype=np.float64)

        # Transverse momentum pT and pseudorapidity eta
        pt = np.sqrt(px**2 + py**2)
        p_mag = np.sqrt(px**2 + py**2 + pz**2) + 1e-8
        eta = 0.5 * np.log(np.clip((p_mag + pz) / (p_mag - pz + 1e-8), 1e-8, 1e8))

        # Detector track features
        d0 = np.array(t_row["d0"], dtype=np.float64) if len(t_row["d0"]) > 0 else np.array([0.0])
        z0 = np.array(t_row["z0"], dtype=np.float64) if len(t_row["z0"]) > 0 else np.array([0.0])
        qop = np.array(t_row["qop"], dtype=np.float64) if len(t_row["qop"]) > 0 else np.array([0.0])

        rows.append({
            "n_particles": len(px),
            "n_charged": int(np.sum(np.abs(charge) > 0)),
            "n_tracks": len(t_row["track_id"]),
            "ht_scalar_pt": float(np.sum(pt)),
            "max_pt": float(np.max(pt)) if len(pt) > 0 else 0.0,
            "mean_pt": float(np.mean(pt)) if len(pt) > 0 else 0.0,
            "std_pt": float(np.std(pt)) if len(pt) > 0 else 0.0,
            "total_energy": float(np.sum(energy)),
            "max_energy": float(np.max(energy)) if len(energy) > 0 else 0.0,
            "mean_abs_eta": float(np.mean(np.abs(eta))) if len(eta) > 0 else 0.0,
            "max_mass": float(np.max(mass)) if len(mass) > 0 else 0.0,
            "n_heavy_particles": int(np.sum(mass > 1.0)),
            "mean_abs_d0": float(np.mean(np.abs(d0))),
            "std_z0": float(np.std(z0)),
            "mean_abs_qop": float(np.mean(np.abs(qop))),
            "label": label
        })
    return pd.DataFrame(rows)

print("Extracting High-Energy Physics features from CERN ColliderML events...")
df_higgs = load_channel_features("ggf", label=1)   # Signal: Higgs Boson (ggF)
df_ttbar = load_channel_features("ttbar", label=0) # Background: Top-Quark Pair (ttbar)
dataset = pd.concat([df_higgs, df_ttbar], ignore_index=True)

X = dataset.drop(columns=["label"])
y = dataset["label"].values
feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. Train Model 1: XGBoost Classifier
print("\n[1/2] Training XGBoost Physics Event Classifier...")
xgb_model = xgb.XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42,
    eval_metric="logloss"
)
xgb_model.fit(X_train, y_train)
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
xgb_preds = (xgb_probs >= 0.5).astype(int)
xgb_acc = accuracy_score(y_test, xgb_preds)
xgb_auc = roc_auc_score(y_test, xgb_probs)

# 3. Train Model 2: PyTorch Deep Neural Network
print("[2/2] Training PyTorch Deep Neural Network...")
torch.manual_seed(42)

class CollisionNet(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

train_ds = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

dnn_model = CollisionNet(X_train.shape[1])
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(dnn_model.parameters(), lr=2e-3, weight_decay=1e-4)

for epoch in range(45):
    dnn_model.train()
    for bx, by in train_loader:
        optimizer.zero_grad()
        loss = criterion(dnn_model(bx), by)
        loss.backward()
        optimizer.step()

dnn_model.eval()
with torch.no_grad():
    dnn_logits = dnn_model(torch.tensor(X_test_scaled, dtype=torch.float32))
    dnn_probs = torch.sigmoid(dnn_logits).numpy()
dnn_preds = (dnn_probs >= 0.5).astype(int)
dnn_acc = accuracy_score(y_test, dnn_preds)
dnn_auc = roc_auc_score(y_test, dnn_probs)

print("\n================ BENCHMARK RESULTS ================")
print(f"XGBoost Classifier   -> Accuracy: {xgb_acc*100:.2f}% | ROC-AUC: {xgb_auc:.4f}")
print(f"PyTorch Neural Net   -> Accuracy: {dnn_acc*100:.2f}% | ROC-AUC: {dnn_auc:.4f}")
print("===================================================\n")
print("Detailed XGBoost Classification Report (1 = Higgs ggF, 0 = Top-Quark ttbar):")
print(classification_report(y_test, xgb_preds, target_names=["ttbar (Background)", "Higgs ggF (Signal)"]))

# 4. Generate Benchmark & Physics Feature Importance Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot A: ROC Curves
fpr_x, tpr_x, _ = roc_curve(y_test, xgb_probs)
fpr_d, tpr_d, _ = roc_curve(y_test, dnn_probs)
axes[0].plot(fpr_x, tpr_x, label=f"XGBoost (AUC = {xgb_auc:.3f})", lw=2.2)
axes[0].plot(fpr_d, tpr_d, label=f"PyTorch DNN (AUC = {dnn_auc:.3f})", lw=2.2, linestyle="--")
axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
axes[0].set_title("ROC Curve: Higgs (ggF) vs ttbar")
axes[0].set_xlabel("False Positive Rate (Background Efficiency)")
axes[0].set_ylabel("True Positive Rate (Signal Efficiency)")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

# Plot B: Confusion Matrix
cm = confusion_matrix(y_test, xgb_preds)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
            xticklabels=["ttbar", "Higgs ggF"], yticklabels=["ttbar", "Higgs ggF"])
axes[1].set_title("XGBoost Confusion Matrix")
axes[1].set_xlabel("Predicted Event Class")
axes[1].set_ylabel("True Event Class")

# Plot C: Top 10 Physics Feature Importances
importances = pd.Series(xgb_model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(10)
importances.plot(kind="barh", ax=axes[2], color="#1f77b4")
axes[2].set_title("Top 10 Discriminating Physics Features")
axes[2].set_xlabel("XGBoost Feature Importance")
axes[2].grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("results/model_evaluation.png", dpi=200)
print("Saved evaluation plot to: results/model_evaluation.png")
