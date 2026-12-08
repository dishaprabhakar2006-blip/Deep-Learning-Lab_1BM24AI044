"""NumPy vanilla RNN, BPTT gradient check, and spoken-digit MFCC classification."""
import argparse
import glob
import os
import re
import urllib.request
import zipfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence
import matplotlib.pyplot as plt


FSDD_URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/tags/v1.0.10.zip"


def forward(xs, Wxh, Whh, Why, bh, by):
    h = np.zeros((Whh.shape[0], 1))
    states = [h]
    for x in xs:
        h = np.tanh(Wxh @ x.reshape(-1, 1) + Whh @ h + bh.reshape(-1, 1))
        states.append(h)
    return Why @ h + by.reshape(-1, 1), states


def loss_grads(xs, target, p):
    Wxh, Whh, Why, bh, by = p
    logits, states = forward(xs, *p)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    loss = -np.log(probs[target, 0] + 1e-12)
    dy = probs.copy()
    dy[target, 0] -= 1
    dWhy = dy @ states[-1].T
    dby = dy[:, 0]
    dh = Why.T @ dy
    dWxh = np.zeros_like(Wxh)
    dWhh = np.zeros_like(Whh)
    dbh = np.zeros_like(bh)
    for t in reversed(range(len(xs))):
        da = dh[:, 0] * (1 - states[t + 1][:, 0] ** 2)
        dWxh += da[:, None] @ xs[t][None, :]
        dWhh += da[:, None] @ states[t].T
        dbh += da
        dh = Whh.T @ da[:, None]
    return loss, (dWxh, dWhh, dWhy, dbh, dby), states


def gradient_check():
    rng = np.random.default_rng(3)
    xs = rng.normal(size=(4, 3))
    p = [rng.normal(0, 0.2, s) for s in [(5, 3), (5, 5), (3, 5), (5,), (3,)]]
    target = 1
    _, grads, states = loss_grads(xs, target, p)
    eps = 1e-5
    err = 0
    for j, a in enumerate(p):
        for ix in np.ndindex(a.shape):
            old = a[ix]
            a[ix] = old + eps
            lp = loss_grads(xs, target, p)[0]
            a[ix] = old - eps
            lm = loss_grads(xs, target, p)[0]
            a[ix] = old
            err = max(err, abs((lp - lm) / (2 * eps) - grads[j][ix]))
    print(f"Numerical gradient check max absolute error: {err:.3e}")
    os.makedirs("program_5_rnn_bptt", exist_ok=True)
    plt.figure()
    plt.plot([np.linalg.norm(s) for s in states], marker="o")
    plt.xlabel("Time step")
    plt.ylabel("Hidden-state norm")
    plt.title("RNN hidden-state evolution")
    plt.savefig("program_5_rnn_bptt/hidden_state.png", dpi=150)
    plt.close()
    print("Saved hidden-state plot.")


def prepare_fsdd(output_path, data_dir):
    """Download FSDD and create fixed-length MFCCs using its official index split."""
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError("Install librosa first: pip install librosa>=0.10.2") from exc

    os.makedirs(data_dir, exist_ok=True)
    archive_path = os.path.join(data_dir, "fsdd_v1.0.10.zip")
    extract_dir = os.path.join(data_dir, "fsdd_v1.0.10")
    if not os.path.isdir(extract_dir):
        if not os.path.isfile(archive_path):
            print("Downloading Free Spoken Digit Dataset (FSDD v1.0.10)...")
            urllib.request.urlretrieve(FSDD_URL, archive_path)
        print("Extracting FSDD...")
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(data_dir)
        candidates = glob.glob(os.path.join(data_dir, "free-spoken-digit-dataset-*"))
        if not candidates:
            raise FileNotFoundError("Could not locate extracted FSDD folder.")
        os.replace(candidates[0], extract_dir)

    recordings = glob.glob(os.path.join(extract_dir, "**", "recordings", "*.wav"), recursive=True)
    if not recordings:
        recordings = glob.glob(os.path.join(extract_dir, "**", "*.wav"), recursive=True)
    if not recordings:
        raise FileNotFoundError("No WAV recordings found in the downloaded FSDD archive.")

    features, labels, lengths, train_mask = [], [], [], []
    max_frames = 100
    for wav_path in sorted(recordings):
        filename = os.path.basename(wav_path)
        match = re.match(r"([0-9])_([A-Za-z]+)_([0-9]+)\.wav$", filename)
        if not match:
            continue
        digit, _speaker, take = match.groups()
        audio, sr = librosa.load(wav_path, sr=8000, mono=True)
        mfcc = librosa.feature.mfcc(
            y=audio, sr=sr, n_mfcc=20, n_fft=256, hop_length=80, n_mels=40
        ).T.astype("float32")
        valid_length = min(len(mfcc), max_frames)
        mfcc = mfcc[:max_frames]
        if len(mfcc) < max_frames:
            mfcc = np.pad(mfcc, ((0, max_frames - len(mfcc)), (0, 0)))
        features.append(mfcc)
        lengths.append(valid_length)
        labels.append(int(digit))
        # FSDD defines recordings numbered 0-4 as test and 5-49 as train.
        train_mask.append(int(take) >= 5)

    if not features:
        raise RuntimeError("No FSDD files matched the expected digit_speaker_index.wav format.")
    X = np.stack(features)
    y = np.asarray(labels, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    train_mask = np.asarray(train_mask, dtype=bool)
    X_train, y_train, len_train = X[train_mask], y[train_mask], lengths[train_mask]
    X_test, y_test, len_test = X[~train_mask], y[~train_mask], lengths[~train_mask]
    if len(X_train) == 0 or len(X_test) == 0:
        raise RuntimeError("FSDD train/test split is empty; check the downloaded archive.")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez_compressed(output_path, X_train=X_train, y_train=y_train,
                        len_train=len_train, X_test=X_test, y_test=y_test,
                        len_test=len_test)
    print(f"Prepared MFCC dataset: train={len(y_train)}, test={len(y_test)}, "
          f"features={X.shape[2]}, frames={X.shape[1]}")
    print(f"Saved prepared data to {output_path}")


def train_mfcc(path, epochs, batch_size=32):
    if not os.path.exists(path):
        print("MFCC file missing:", path)
        print("Use --prepare-fsdd to download FSDD and generate MFCC features.")
        return

    data = np.load(path)
    if {"X_train", "y_train", "X_test", "y_test"}.issubset(data.files):
        X_train, y_train = data["X_train"].astype("float32"), data["y_train"].astype("int64")
        X_test, y_test = data["X_test"].astype("float32"), data["y_test"].astype("int64")
        len_train = data["len_train"].astype("int64") if "len_train" in data else np.full(len(y_train), X_train.shape[1])
        len_test = data["len_test"].astype("int64") if "len_test" in data else np.full(len(y_test), X_test.shape[1])
    elif {"X", "y"}.issubset(data.files):
        # Backward-compatible path for user-prepared NPZ files.
        X, y = data["X"].astype("float32"), data["y"].astype("int64")
        if X.ndim != 3 or len(X) != len(y) or len(y) < 2:
            raise ValueError("X must be (N,T,F), y must be (N,), and N must be at least 2.")
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(y))
        split = max(1, int(0.8 * len(y)))
        X_train, y_train = X[indices[:split]], y[indices[:split]]
        X_test, y_test = X[indices[split:]], y[indices[split:]]
        len_train = np.full(len(y_train), X_train.shape[1], dtype=np.int64)
        len_test = np.full(len(y_test), X_test.shape[1], dtype=np.int64)
    else:
        raise ValueError("NPZ must contain X_train/y_train/X_test/y_test or X/y.")

    if X_train.ndim != 3 or X_test.ndim != 3 or X_train.shape[2] != X_test.shape[2]:
        raise ValueError("MFCC arrays must have shape (N,T,F) with matching feature dimensions.")
    if np.any(len_train < 1) or np.any(len_test < 1):
        raise ValueError("Every MFCC sequence must contain at least one valid frame.")
    # Compute normalization statistics from real frames only (exclude padding).
    valid_train_frames = np.concatenate([x[:n] for x, n in zip(X_train, len_train)], axis=0)
    mean = valid_train_frames.mean(axis=0, keepdims=True)
    std = valid_train_frames.std(axis=0, keepdims=True) + 1e-6
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    train_valid_mask = (np.arange(X_train.shape[1])[None, :] < len_train[:, None])[:, :, None]
    test_valid_mask = (np.arange(X_test.shape[1])[None, :] < len_test[:, None])[:, :, None]
    X_train = np.where(train_valid_mask, X_train, 0.0)
    X_test = np.where(test_valid_mask, X_test, 0.0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(len_train), torch.tensor(y_train)),
        batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test), torch.tensor(len_test), torch.tensor(y_test)),
        batch_size=64
    )
    model = nn.GRU(X_train.shape[2], 128, batch_first=True).to(device)
    head = nn.Linear(128, 10).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=2e-3)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, lengths, target in train_loader:
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            _, hidden = model(packed)
            loss = nn.functional.cross_entropy(head(hidden[-1]), target)
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(target)

        model.eval()
        correct = count = 0
        with torch.no_grad():
            for x, lengths, target in test_loader:
                x, target = x.to(device), target.to(device)
                packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
                _, hidden = model(packed)
                correct += (head(hidden[-1]).argmax(1) == target).sum().item()
                count += len(target)
        print(f"MFCC epoch {epoch + 1}: train_loss={total_loss / len(y_train):.4f}, "
              f"test_accuracy={correct / count:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mfcc", default="data/spoken_digits_mfcc.npz")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--prepare-fsdd", action="store_true",
                        help="Download FSDD and prepare MFCC features before training.")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    gradient_check()
    if args.prepare_fsdd:
        prepare_fsdd(args.mfcc, args.data_dir)
    train_mfcc(args.mfcc, args.epochs)
