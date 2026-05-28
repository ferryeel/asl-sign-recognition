"""
Entraînement : Reconnaissance de la Langue des Signes Américaine (ASL)
Dataset     : Kaggle ASL Signs (250 mots courants, landmarks MediaPipe pré-extraits)

──────────────────────────────────────────────────────────────────────────────
PRÉREQUIS
──────────────────────────────────────────────────────────────────────────────
    pip install torch pandas pyarrow scikit-learn kaggle

TÉLÉCHARGEMENT DU DATASET (une seule fois)
──────────────────────────────────────────────────────────────────────────────
    1. Créer un compte sur kaggle.com
    2. Profil → Settings → Create New API Token  →  kaggle.json téléchargé
    3. Copier kaggle.json dans  C:/Users/<you>/.kaggle/kaggle.json
    4. Dans ce dossier, lancer :
           kaggle competitions download -c asl-signs
    5. Dézipper dans un dossier  asl-signs/  (même répertoire que ce script)

UTILISATION
──────────────────────────────────────────────────────────────────────────────
    python sign_train.py              # entraînement complet (~30 min CPU)
    python sign_train.py --quick      # 5 époques pour tester le pipeline

Sorties : sign_model.onnx  +  sign_labels.json  (utilisés par le détecteur)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

# ─────────────────────────── Hyperparamètres ────────────────────────────────

SEQ_LEN     = 30       # frames par séquence (via rééchantillonnage)
N_FEATURES  = 84       # 21 landmarks × 2 coords (x,y) × 2 mains
HIDDEN      = 128
N_LAYERS    = 2
BATCH       = 512
LR          = 1e-3
EPOCHS_FULL = 50
EPOCHS_QUICK = 5
SIGN_THRESHOLD = 0.50  # confiance minimale pour afficher un signe

DATA_DIR    = "asl-signs"
CACHE_PATH  = "sign_cache.npz"
MODEL_PATH  = "sign_model.onnx"
LABELS_PATH = "sign_labels.json"


# ─────────────────────────── Dataset PyTorch ────────────────────────────────

class AslDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# ─────────────────────────── Architecture LSTM ──────────────────────────────

class SignLSTM(nn.Module):
    def __init__(self, n_features: int, hidden: int, n_layers: int, n_classes: int):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, n_layers,
            batch_first=True, bidirectional=True, dropout=0.4
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


# ─────────────────────────── Traitement données ─────────────────────────────

def _hand_feats(group: pd.DataFrame, hand_type: str) -> np.ndarray:
    h = group[group["type"] == hand_type].sort_values("landmark_index")
    if len(h) < 21:
        return np.zeros(42, dtype=np.float32)
    return np.concatenate([
        h["x"].values[:21].astype(np.float32),
        h["y"].values[:21].astype(np.float32),
    ])


def load_sequence(path: str) -> np.ndarray | None:
    """Charge un fichier parquet → tableau (T, 84)."""
    try:
        df = pd.read_parquet(
            path, columns=["frame", "type", "landmark_index", "x", "y"]
        )
    except Exception:
        return None

    frames = []
    for _, fg in df.groupby("frame", sort=True):
        feat = np.concatenate([
            _hand_feats(fg, "left_hand"),
            _hand_feats(fg, "right_hand"),
        ])
        frames.append(feat)

    return np.array(frames, dtype=np.float32) if frames else None


def resample(seq: np.ndarray, target: int) -> np.ndarray:
    """Rééchantillonne une séquence à exactement `target` trames."""
    T = len(seq)
    if T == target:
        return seq
    idx = np.linspace(0, T - 1, target)
    lo  = np.floor(idx).astype(int).clip(0, T - 2)
    hi  = lo + 1
    t   = (idx - lo)[:, np.newaxis]
    return (seq[lo] * (1 - t) + seq[hi] * t).astype(np.float32)


def build_cache() -> tuple[np.ndarray, np.ndarray]:
    """Parcourt tout le dataset et construit sign_cache.npz + sign_labels.json."""
    csv_path = os.path.join(DATA_DIR, "train.csv")
    if not os.path.exists(csv_path):
        print(f"Fichier introuvable : {csv_path}")
        print("Consultez les instructions en haut de ce script.")
        sys.exit(1)

    df_train = pd.read_csv(csv_path)
    le = LabelEncoder()
    y_all = le.fit_transform(df_train["sign"])

    X_list, y_list = [], []
    total = len(df_train)
    print(f"Traitement de {total} séquences…")

    for i, row in df_train.iterrows():
        if i % 2000 == 0:
            print(f"  {i}/{total}", end="\r", flush=True)
        path = os.path.join(DATA_DIR, row["path"])
        seq = load_sequence(path)
        if seq is None or len(seq) < 3:
            continue
        X_list.append(resample(seq, SEQ_LEN))
        y_list.append(int(y_all[i]))

    print(f"\n{len(X_list)} séquences valides sur {total}.")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    np.savez_compressed(CACHE_PATH, X=X, y=y)
    labels = le.classes_.tolist()
    with open(LABELS_PATH, "w") as f:
        json.dump(labels, f)

    print(f"Cache sauvegardé : {CACHE_PATH}")
    print(f"Labels sauvegardés : {LABELS_PATH}  ({len(labels)} classes)")
    return X, y


# ─────────────────────────── Entraînement ───────────────────────────────────

def train(epochs: int) -> None:
    # 1. Données
    if os.path.exists(CACHE_PATH) and os.path.exists(LABELS_PATH):
        print("Chargement du cache…")
        data = np.load(CACHE_PATH)
        X, y = data["X"], data["y"]
        with open(LABELS_PATH) as f:
            labels = json.load(f)
    else:
        X, y = build_cache()
        with open(LABELS_PATH) as f:
            labels = json.load(f)

    n_classes = len(labels)
    print(f"Séquences : {len(X)} | Classes : {n_classes} | Device : ", end="")

    # 2. Split train / val
    perm  = np.random.default_rng(42).permutation(len(X))
    cut   = int(0.85 * len(X))
    tr, va = perm[:cut], perm[cut:]

    train_dl = DataLoader(
        AslDataset(X[tr], y[tr]), batch_size=BATCH, shuffle=True, num_workers=0
    )
    val_dl = DataLoader(
        AslDataset(X[va], y[va]), batch_size=BATCH, num_workers=0
    )

    # 3. Modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    model   = SignLSTM(N_FEATURES, HIDDEN, N_LAYERS, n_classes).to(device)
    opt     = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc, best_path = 0.0, "sign_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for Xb, yb in train_dl:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
        sched.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for Xb, yb in val_dl:
                preds = model(Xb.to(device)).argmax(1).cpu()
                correct += (preds == yb).sum().item()
                total   += len(yb)
        acc = correct / total
        print(f"Epoch {epoch:3d}/{epochs}  loss={total_loss/len(train_dl):.4f}  val_acc={acc:.3f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_path)

    # 4. Export ONNX
    print(f"\nMeilleure val_acc : {best_acc:.3f}")
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.cpu().eval()
    dummy = torch.zeros(1, SEQ_LEN, N_FEATURES)
    torch.onnx.export(
        model, dummy, MODEL_PATH,
        input_names=["landmarks"],
        output_names=["logits"],
        opset_version=14,
        dynamic_axes={"landmarks": {0: "batch"}},
    )
    print(f"Modèle exporté    : {MODEL_PATH}")
    print(f"Labels sauvegardés : {LABELS_PATH}")
    if os.path.exists(best_path):
        os.remove(best_path)


# ─────────────────────────── Point d'entrée ─────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="5 époques (test du pipeline)")
    args = parser.parse_args()

    epochs = EPOCHS_QUICK if args.quick else EPOCHS_FULL
    print(f"Entraînement : {epochs} époques\n")
    train(epochs)
