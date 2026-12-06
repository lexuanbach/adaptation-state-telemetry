from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import pickle
import platform
import random
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy.io import loadmat
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


EXTERNAL_FEATURES = [
    "input_mean",
    "input_std",
    "entropy",
    "max_probability",
    "class_coverage",
    "prediction_change",
]
INTERNAL_FEATURES = [
    "update_ratio",
    "gradient_norm",
    "weight_norm",
    "representation_drift",
    "activation_participation_ratio",
    "optimizer_state_norm",
]
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR100_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
SVHN_URLS = {
    "train": ("https://ufldl.stanford.edu/housenumbers/train_32x32.mat", "e26dedcc434d2e4c54c9b2d4a06d8373"),
    "test": ("https://ufldl.stanford.edu/housenumbers/test_32x32.mat", "eb5a983be6a315427106f1b164d9cef3"),
}
CIFAR_HF = {
    "train": (
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet",
        "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    ),
    "test": (
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
        "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    ),
}


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


class DigitsNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Linear(96, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(48, 10)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.features(x)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


class CifarNet(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.features(x)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


class ResidualBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class CifarResNet18(nn.Module):
    """ResNet-18 adapted to 32-by-32 inputs."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._layer(64, 2, 1)
        self.layer2 = self._layer(128, 2, 2)
        self.layer3 = self._layer(256, 2, 2)
        self.layer4 = self._layer(512, 2, 2)
        self.classifier = nn.Linear(512, num_classes)

    def _layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend(ResidualBlock(channels, channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        features = F.adaptive_avg_pool2d(out, 1).flatten(1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


def _download_cifar(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    extracted = root / "cifar-10-batches-py"
    if extracted.exists():
        return extracted
    if not archive.exists() or hashlib.md5(archive.read_bytes()).hexdigest() != CIFAR_MD5:
        urllib.request.urlretrieve(CIFAR_URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != CIFAR_MD5:
        raise RuntimeError("CIFAR-10 archive checksum mismatch")
    with tarfile.open(archive, "r:gz") as handle:
        root_resolved = root.resolve()
        for member in handle.getmembers():
            target = (root / member.name).resolve()
            if root_resolved not in target.parents and target != root_resolved:
                raise RuntimeError("Unsafe path in CIFAR archive")
        handle.extractall(root)
    return extracted


def _read_cifar_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        record = pickle.load(handle, encoding="bytes")
    x = record[b"data"].reshape(-1, 3, 32, 32).astype("float32") / 255.0
    y = np.asarray(record[b"labels"], dtype="int64")
    return x, y


def _download_archive(url: str, expected_md5: str, root: Path, archive_name: str, folder_name: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    archive = root / archive_name
    extracted = root / folder_name
    if extracted.exists():
        return extracted
    if not archive.exists() or hashlib.md5(archive.read_bytes()).hexdigest() != expected_md5:
        urllib.request.urlretrieve(url, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != expected_md5:
        raise RuntimeError(f"Dataset archive checksum mismatch: {archive_name}")
    with tarfile.open(archive, "r:gz") as handle:
        root_resolved = root.resolve()
        for member in handle.getmembers():
            target = (root / member.name).resolve()
            if root_resolved not in target.parents and target != root_resolved:
                raise RuntimeError("Unsafe path in dataset archive")
        handle.extractall(root)
    return extracted


def _download_cifar100(root: Path) -> Path:
    return _download_archive(CIFAR100_URL, CIFAR100_MD5, root, "cifar-100-python.tar.gz", "cifar-100-python")


def _read_cifar100_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as handle:
        record = pickle.load(handle, encoding="bytes")
    x = record[b"data"].reshape(-1, 3, 32, 32).astype("float32") / 255.0
    y = np.asarray(record[b"fine_labels"], dtype="int64")
    return x, y


def _download_svhn(root: Path) -> tuple[Path, Path]:
    folder = root / "svhn"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for split, (url, expected_md5) in SVHN_URLS.items():
        path = folder / f"{split}_32x32.mat"
        if not path.exists() or hashlib.md5(path.read_bytes()).hexdigest() != expected_md5:
            urllib.request.urlretrieve(url, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != expected_md5:
            raise RuntimeError(f"SVHN {split} object checksum mismatch")
        paths.append(path)
    return paths[0], paths[1]


def _read_svhn(path: Path) -> tuple[np.ndarray, np.ndarray]:
    record = loadmat(path)
    x = np.transpose(record["X"], (3, 2, 0, 1)).astype("float32") / 255.0
    y = record["y"].reshape(-1).astype("int64") % 10
    return x, y


def _download_cifar_hf(root: Path) -> tuple[Path, Path]:
    folder = root / "cifar10-hf"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for split, (url, expected_sha256) in CIFAR_HF.items():
        path = folder / f"{split}.parquet"
        if not path.exists() or file_sha256(path) != expected_sha256:
            urllib.request.urlretrieve(url, path)
        if file_sha256(path) != expected_sha256:
            raise RuntimeError(f"CIFAR-10 {split} object checksum mismatch")
        paths.append(path)
    return paths[0], paths[1]


def _read_cifar_parquet(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path, columns=["img", "label"])
    images = []
    for record in frame.img:
        with Image.open(io.BytesIO(record["bytes"])) as image:
            images.append(np.asarray(image.convert("RGB"), dtype="float32").transpose(2, 0, 1) / 255.0)
    return np.stack(images), frame.label.to_numpy(dtype="int64")


def load_data(config: dict[str, Any]) -> tuple[TensorDataset, TensorDataset, nn.Module]:
    seed = int(config["seed"])
    if config["dataset"] == "digits":
        bundle = load_digits()
        x = (bundle.images.astype("float32") / 16.0)[:, None, :, :]
        y = bundle.target.astype("int64")
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.35, random_state=seed, stratify=y
        )
        model: nn.Module = DigitsNet()
    elif config["dataset"] == "cifar10":
        if config.get("cifar_source") == "huggingface-uoft":
            train_path, test_path = _download_cifar_hf(Path(config["data_dir"]))
            x_train, y_train = _read_cifar_parquet(train_path)
            x_test, y_test = _read_cifar_parquet(test_path)
        else:
            folder = _download_cifar(Path(config["data_dir"]))
            train_parts = [_read_cifar_batch(folder / f"data_batch_{i}") for i in range(1, 6)]
            x_train = np.concatenate([p[0] for p in train_parts])
            y_train = np.concatenate([p[1] for p in train_parts])
            x_test, y_test = _read_cifar_batch(folder / "test_batch")
        rng = np.random.default_rng(seed)
        train_idx = rng.permutation(len(y_train))[: int(config["cifar_train_limit"])]
        test_idx = rng.permutation(len(y_test))[: int(config["cifar_test_limit"])]
        x_train, y_train = x_train[train_idx], y_train[train_idx]
        x_test, y_test = x_test[test_idx], y_test[test_idx]
        model = CifarResNet18(10) if config.get("backbone") == "resnet18" else CifarNet(10)
    elif config["dataset"] == "cifar100":
        folder = _download_cifar100(Path(config["data_dir"]))
        x_train, y_train = _read_cifar100_batch(folder / "train")
        x_test, y_test = _read_cifar100_batch(folder / "test")
        rng = np.random.default_rng(seed)
        train_idx = rng.permutation(len(y_train))[: int(config.get("cifar_train_limit", len(y_train)))]
        test_idx = rng.permutation(len(y_test))[: int(config.get("cifar_test_limit", len(y_test)))]
        x_train, y_train = x_train[train_idx], y_train[train_idx]
        x_test, y_test = x_test[test_idx], y_test[test_idx]
        model = CifarResNet18(100) if config.get("backbone") == "resnet18" else CifarNet(100)
    elif config["dataset"] == "svhn":
        train_path, test_path = _download_svhn(Path(config["data_dir"]))
        x_train, y_train = _read_svhn(train_path)
        x_test, y_test = _read_svhn(test_path)
        rng = np.random.default_rng(seed)
        train_idx = rng.permutation(len(y_train))[: int(config.get("train_limit", len(y_train)))]
        test_idx = rng.permutation(len(y_test))[: int(config.get("test_limit", len(y_test)))]
        x_train, y_train = x_train[train_idx], y_train[train_idx]
        x_test, y_test = x_test[test_idx], y_test[test_idx]
        model = CifarResNet18(10) if config.get("backbone") == "resnet18" else CifarNet(10)
    else:
        raise ValueError(f"Unsupported dataset: {config['dataset']}")
    train = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    test = TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test))
    return train, test, model


def split_source_calibration(
    train: TensorDataset,
    count: int,
    seed: int,
) -> tuple[TensorDataset, TensorDataset]:
    if count <= 0 or count >= len(train):
        raise ValueError("source_calibration_examples must be between 1 and len(train)-1")
    generator = np.random.default_rng(seed)
    indices = generator.permutation(len(train))
    calibration_indices = torch.from_numpy(indices[:count])
    training_indices = torch.from_numpy(indices[count:])
    tensors = train.tensors
    calibration = TensorDataset(*(tensor[calibration_indices] for tensor in tensors))
    remaining = TensorDataset(*(tensor[training_indices] for tensor in tensors))
    return remaining, calibration


def train_source(
    model: nn.Module,
    train: TensorDataset,
    config: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    model.to(device)
    loader = DataLoader(
        train,
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(config["seed"])),
    )
    if config.get("backbone") == "resnet18":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=float(config["learning_rate"]), momentum=0.9, weight_decay=5e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config["train_epochs"]))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
        scheduler = None
    model.train()
    for _ in range(int(config["train_epochs"])):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if config.get("train_augmentation") and x.ndim == 4 and x.shape[-1] == 32:
                padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
                offset_y = int(torch.randint(0, 9, (1,), device=device))
                offset_x = int(torch.randint(0, 9, (1,), device=device))
                x = padded[:, :, offset_y : offset_y + 32, offset_x : offset_x + 32]
                flip = torch.rand(len(x), device=device) < 0.5
                x[flip] = x[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
    return model.cpu()


def evaluate_accuracy(model: nn.Module, data: TensorDataset, device: torch.device) -> float:
    model.to(device).eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in DataLoader(data, batch_size=256):
            pred = model(x.to(device)).argmax(1).cpu()
            correct += int((pred == y).sum())
            total += len(y)
    return correct / max(total, 1)


def configure_tent(model: nn.Module, learning_rate: float):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adaptive = []
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.train()
            module.track_running_stats = False
            if module.weight is not None:
                module.weight.requires_grad_(True)
                adaptive.append(module.weight)
            if module.bias is not None:
                module.bias.requires_grad_(True)
                adaptive.append(module.bias)
    return adaptive, torch.optim.SGD(adaptive, lr=learning_rate, momentum=0.9)


#: Adaptation paths that update batch-normalization affine parameters by gradient descent.
GRADIENT_METHODS = {"tent", "sar", "rdumb", "guarded", "cotta", "eata"}
#: Adaptation paths that update the classifier without backpropagation.
PROTOTYPE_METHODS = {"t3a"}


def configure_prototypes(model: nn.Module):
    """Backprop-free adaptation: the classifier becomes a nearest-centroid head over frozen features.

    The rows are rescaled to a common norm and the bias is removed, so that ``W z`` ranks classes by
    cosine similarity to the class centroid, which is the decision rule the support-set method defines.
    The source rows are the initial centroids, and the backbone, including its normalization
    statistics, stays frozen.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    with torch.no_grad():
        weight = model.classifier.weight
        scale = weight.norm(dim=1, keepdim=True).mean()
        weight.mul_(scale / weight.norm(dim=1, keepdim=True).clamp_min(1e-12))
        if model.classifier.bias is not None:
            model.classifier.bias.zero_()
    return list(model.classifier.parameters()), None


def _bn_affine(model: nn.Module) -> list[torch.Tensor]:
    """The batch-normalization affine parameters, in the order ``configure_tent`` returns them."""
    selected = []
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if module.weight is not None:
                selected.append(module.weight)
            if module.bias is not None:
                selected.append(module.bias)
    return selected


def _light_augment(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Flip-and-shift view used to average teacher predictions; deterministic in ``seed``."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    flip = torch.rand(len(x), generator=generator) < 0.5
    shift_y = int(torch.randint(0, 5, (1,), generator=generator)) - 2
    shift_x = int(torch.randint(0, 5, (1,), generator=generator)) - 2
    out = x.clone()
    out[flip.to(x.device)] = out[flip.to(x.device)].flip(-1)
    return torch.roll(out, shifts=(shift_y, shift_x), dims=(-2, -1))


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * probabilities.clamp_min(1e-8).log()).sum(1)


def _proxy_threshold(errors: np.ndarray, uncertainty: np.ndarray) -> float:
    """Select the uncertainty threshold that maximizes source-calibration F1."""
    candidates = np.unique(np.quantile(uncertainty, np.linspace(0.0, 1.0, 201)))
    best_threshold = float(candidates[0])
    best_f1 = -1.0
    for threshold in candidates:
        value = f1_score(errors, uncertainty > threshold, zero_division=0)
        if value > best_f1:
            best_f1 = value
            best_threshold = float(threshold)
    return best_threshold


def _calibration_predictions(
    model: nn.Module,
    calibration: TensorDataset,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    training_states = [module.training for module in model.modules()]
    model.eval()
    uncertainties, errors = [], []
    with torch.no_grad():
        for x, y in DataLoader(calibration, batch_size=512, shuffle=False):
            probabilities = model(x.to(device)).softmax(1)
            uncertainties.append((1.0 - probabilities.max(1).values).cpu().numpy())
            errors.append((probabilities.argmax(1).cpu() != y).numpy().astype(float))
    for module, training in zip(model.modules(), training_states):
        module.train(training)
    return np.concatenate(errors), np.concatenate(uncertainties)


def _atc_threshold(scores: np.ndarray, correct: np.ndarray) -> float:
    """Return the official ATC balance threshold for a confidence score."""
    order = np.argsort(scores)
    sorted_scores = np.asarray(scores, dtype=float)[order]
    sorted_correct = np.asarray(correct, dtype=bool)[order]
    false_positive = int((~sorted_correct).sum())
    false_negative = 0
    best_gap = abs(false_positive - false_negative)
    threshold = float(sorted_scores[0])
    for score, is_correct in zip(sorted_scores, sorted_correct):
        if is_correct:
            false_negative += 1
        else:
            false_positive -= 1
        gap = abs(false_positive - false_negative)
        if gap < best_gap:
            best_gap = gap
            threshold = float(score)
    return threshold


def _output_baseline_calibration(
    model: nn.Module,
    calibration: TensorDataset,
    device: torch.device,
) -> dict[str, float | int]:
    """Calibrate ATC and confidence baselines on held-out labeled source data."""
    training_states = [module.training for module in model.modules()]
    model.eval()
    confidence_parts, entropy_parts, correct_parts = [], [], []
    with torch.no_grad():
        for x, y in DataLoader(calibration, batch_size=512, shuffle=False):
            probabilities = model(x.to(device)).softmax(1)
            confidence_parts.append(probabilities.max(1).values.cpu().numpy())
            entropy_parts.append(
                (probabilities * probabilities.clamp_min(1e-8).log()).sum(1).cpu().numpy()
            )
            correct_parts.append((probabilities.argmax(1).cpu() == y).numpy())
    for module, training in zip(model.modules(), training_states):
        module.train(training)
    confidence = np.concatenate(confidence_parts)
    negative_entropy = np.concatenate(entropy_parts)
    correct = np.concatenate(correct_parts)
    return {
        "atc_max_confidence_threshold": _atc_threshold(confidence, correct),
        "atc_negative_entropy_threshold": _atc_threshold(negative_entropy, correct),
        "source_accuracy": float(correct.mean()),
        "source_mean_confidence": float(confidence.mean()),
        "calibration_examples": int(len(correct)),
    }


def _mano_score(logits: torch.Tensor, p: int = 4, eta: float = 5.0) -> float:
    """Compute MaNo with the official softrun rule on one unlabeled batch."""
    uniform_cross_entropy = float((torch.logsumexp(logits, dim=1) - logits.mean(1)).mean())
    if uniform_cross_entropy > eta:
        normalized = logits.softmax(1)
    else:
        values = 1.0 + logits + logits.square() / 2.0
        values = values - values.min(dim=1, keepdim=True).values
        normalized = F.normalize(values, p=1, dim=1)
    scale = float((normalized.shape[0] * normalized.shape[1]) ** (1.0 / p))
    return float(torch.linalg.vector_norm(normalized, ord=p) / scale)


def split_monitor_calibration(calibration: TensorDataset) -> tuple[TensorDataset, TensorDataset]:
    """Separate proxy-threshold selection from confidence-bound evaluation."""
    cut = len(calibration) // 2
    if cut < 1 or len(calibration) - cut < 1:
        raise ValueError("Sequential monitoring needs at least two calibration examples")
    tensors = calibration.tensors
    tuning = TensorDataset(*(tensor[:cut] for tensor in tensors))
    evaluation = TensorDataset(*(tensor[cut:] for tensor in tensors))
    return tuning, evaluation


def _sequential_calibration_state(
    model: nn.Module,
    calibration: TensorDataset,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float | int]:
    """Calibrate one monitored model with split data and finite-look bounds."""
    tuning, evaluation = split_monitor_calibration(calibration)
    tuning_errors, tuning_uncertainty = _calibration_predictions(model, tuning, device)
    threshold = _proxy_threshold(tuning_errors, tuning_uncertainty)
    errors, uncertainty = _calibration_predictions(model, evaluation, device)
    settings = config.get("sequential_monitor", {})
    alpha_source = float(settings.get("alpha_source", 0.025))
    alpha_test = float(settings.get("alpha_test", 0.025))
    interval = int(settings.get("calibration_interval", 5))
    # One source-model calibration plus all scheduled adapted-model looks.
    calibration_looks = 1 + math.ceil(int(config["stream_batches"]) / interval)
    source_alpha_per_look = alpha_source / calibration_looks
    pfp_alpha_per_look = (alpha_test / 2.0) / calibration_looks
    source_radius = math.sqrt(math.log(1.0 / source_alpha_per_look) / (2.0 * len(errors)))
    false_positive = float(np.mean((uncertainty > threshold) & (errors == 0)))
    false_positive_radius = math.sqrt(math.log(1.0 / pfp_alpha_per_look) / (2.0 * len(errors)))
    return {
        "lambda_source": threshold,
        "source_risk_upper": min(1.0, float(errors.mean()) + source_radius),
        "source_false_positive_upper": min(1.0, false_positive + false_positive_radius),
        "alpha_test_exceedance": alpha_test / 2.0,
        "tolerance": float(settings.get("tolerance", 0.05)),
        "calibration_looks": calibration_looks,
        "threshold_tuning_examples": len(tuning),
        "bound_evaluation_examples": len(evaluation),
    }


def prepare_sequential_monitor(
    source_model: nn.Module,
    calibration: TensorDataset,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float | int]:
    """Prepare a Schirmer-style source-calibrated sequential risk monitor.

    The construction follows the 0--1-loss specialization of Schirmer et al.:
    maximum-class-probability uncertainty, source-calibrated F1 thresholds,
    a source-risk upper bound, and a time-uniform lower bound on target proxy
    exceedance. We use an explicit alpha-spending Hoeffding sequence instead of
    their tighter conjugate-mixture empirical-Bernstein sequence.
    """
    return _sequential_calibration_state(source_model.to(device), calibration, config, device)


def _sequential_lower_bound(successes: int, observations: int, alpha: float) -> float:
    if observations <= 0:
        return 0.0
    # alpha_n = alpha/[n(n+1)] gives sum_n alpha_n = alpha.
    alpha_n = alpha / (observations * (observations + 1))
    radius = math.sqrt(math.log(1.0 / alpha_n) / (2.0 * observations))
    return max(0.0, successes / observations - radius)


def _flatten(parameters: Iterable[torch.Tensor]) -> torch.Tensor:
    values = [parameter.detach().reshape(-1).cpu() for parameter in parameters]
    return torch.cat(values) if values else torch.zeros(1)


def _monitored_parameters(model: nn.Module, adaptive: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    """Return mutable adaptation state plus the classifier fault surface."""
    selected = list(adaptive)
    seen = {id(parameter) for parameter in selected}
    for parameter in model.classifier.parameters():
        if id(parameter) not in seen:
            selected.append(parameter)
            seen.add(id(parameter))
    return selected


def _optimizer_norm(optimizer: torch.optim.Optimizer | None) -> float:
    if optimizer is None:
        return 0.0
    values = []
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                values.append(value.detach().float().norm().item())
    return float(np.linalg.norm(values)) if values else 0.0


def _effective_rank(features: torch.Tensor) -> float:
    centered = features.detach().float() - features.detach().float().mean(0, keepdim=True)
    if centered.shape[0] < 2:
        return 1.0
    covariance = centered.T @ centered / (centered.shape[0] - 1)
    trace = torch.trace(covariance)
    return float((trace.square() / covariance.square().sum().clamp_min(1e-12)).detach())


def _prediction_distribution_change(
    prediction: torch.Tensor,
    previous_distribution: torch.Tensor | None,
    num_classes: int,
) -> tuple[float, torch.Tensor]:
    """Return total-variation change between consecutive class histograms."""
    distribution = torch.bincount(prediction.detach().cpu(), minlength=num_classes).float()
    distribution /= max(len(prediction), 1)
    change = 0.0 if previous_distribution is None else 0.5 * float(
        (distribution - previous_distribution).abs().sum()
    )
    return change, distribution


def corrupt(x: torch.Tensor, batch: int, total: int, scenario: str, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=x.device).manual_seed(seed * 1009 + batch)
    phase = batch / max(total - 1, 1)
    if scenario == "benign_abrupt":
        severity = 0.05 if phase < 0.4 else 0.33
    elif scenario == "benign_gradual":
        severity = 0.05 + 0.28 * phase
    else:
        severity = 0.05 + 0.28 * (0.5 + 0.5 * math.sin(phase * 4 * math.pi))
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    shifted = (x + severity * noise).clamp(0, 1)
    if (batch // max(total // 4, 1)) % 2 == 1:
        shifted = (shifted * (0.75 + 0.25 * math.cos(phase * math.pi))).clamp(0, 1)
    return shifted


@dataclass
class RunResult:
    trace: pd.DataFrame
    mean_accuracy: float
    worst_accuracy: float
    actions: int


def run_trace(
    source_model: nn.Module,
    test: TensorDataset,
    method: str,
    scenario: str,
    seed: int,
    config: dict[str, Any],
    device: torch.device,
    calibration: TensorDataset | None = None,
    sequential_source: dict[str, float | int] | None = None,
    output_baseline_source: dict[str, float | int] | None = None,
) -> RunResult:
    set_seed(seed)
    model = copy.deepcopy(source_model).to(device)
    source_state = copy.deepcopy(model.state_dict())
    model.train(method in GRADIENT_METHODS)
    adaptive, optimizer = ([], None)
    if method in GRADIENT_METHODS:
        adaptive, optimizer = configure_tent(model, float(config["adapt_learning_rate"]))
    elif method in PROTOTYPE_METHODS:
        adaptive, optimizer = configure_prototypes(model)
    monitored_parameters = _monitored_parameters(model, adaptive)
    teacher = teacher_adaptive = None
    if method == "cotta":
        teacher = copy.deepcopy(model).to(device)
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        teacher_adaptive = _bn_affine(teacher)
    source_adaptive = [parameter.detach().clone() for parameter in adaptive]
    fisher = [torch.zeros_like(parameter) for parameter in adaptive] if method == "eata" else None
    fisher_batches = 0
    redundancy_reference = None
    support_weight = None
    if method in PROTOTYPE_METHODS:
        prior = 1.0 / max(float(config.get("adapt_prototype_rate", 0.05)), 1e-6)
        support_weight = [prior] * int(model.classifier.weight.shape[0])
    reference_feature = None
    previous_prediction_distribution = None
    rows: list[dict[str, Any]] = []
    actions = 0
    batch_size = int(config["batch_size"])
    total_batches = int(config["stream_batches"])
    fault_batch = int(config["fault_batch"])
    indices = np.random.default_rng(seed).integers(0, len(test), size=total_batches * batch_size)
    x_all, y_all = test.tensors
    cs_enabled = bool(config.get("sequential_monitor", {}).get("enabled", False))
    if cs_enabled and (calibration is None or sequential_source is None):
        raise ValueError("Sequential monitoring requires held-out source calibration data")
    cs_lambda = float(sequential_source["lambda_source"]) if sequential_source else 0.0
    cs_source_risk_upper = float(sequential_source["source_risk_upper"]) if sequential_source else 1.0
    cs_false_positive_upper = float(sequential_source["source_false_positive_upper"]) if sequential_source else 1.0
    cs_successes = 0
    cs_observations = 0
    cs_source_risk_sum = 0.0
    cs_false_positive_sum = 0.0
    cs_interval = int(config.get("sequential_monitor", {}).get("calibration_interval", 5))

    clean_scores: list[dict[str, float]] = []
    for batch in range(total_batches):
        selection = torch.from_numpy(indices[batch * batch_size : (batch + 1) * batch_size])
        x, y = x_all[selection].to(device), y_all[selection].to(device)
        x = corrupt(x, batch, total_batches, scenario, seed)
        fault_applies = scenario in {"contamination", "collapse_push"} or method != "source"
        fault_active = not scenario.startswith("benign_") and fault_applies and batch >= fault_batch
        if fault_active and scenario == "contamination":
            amount = max(1, len(x) // 4)
            x[:amount] = torch.rand(x[:amount].shape, generator=torch.Generator(device=device).manual_seed(seed + batch), device=device)
        if fault_active and scenario == "state_corruption" and batch == fault_batch:
            with torch.no_grad():
                for parameter in adaptive:
                    parameter.add_(0.45 * torch.randn_like(parameter))
        if fault_active and scenario == "collapse_push":
            with torch.no_grad():
                model.classifier.bias[0].add_(0.20)

        _synchronize(device)
        pre_probe_start = time.perf_counter()
        before = _flatten(monitored_parameters)
        _synchronize(device)
        pre_probe_seconds = time.perf_counter() - pre_probe_start

        _synchronize(device)
        inference_start = time.perf_counter()
        logits, features = model(x, return_features=True)
        probabilities = logits.softmax(1)
        prediction = probabilities.argmax(1)
        _synchronize(device)
        inference_seconds = time.perf_counter() - inference_start
        entropy_tensor = _entropy(probabilities)
        if output_baseline_source is None:
            atc_max_confidence_accuracy = 0.0
            atc_negative_entropy_accuracy = 0.0
            mano_accuracy_score = 0.0
            difference_of_confidences_accuracy = 0.0
        else:
            max_confidences = probabilities.max(1).values
            negative_entropies = -entropy_tensor
            atc_max_confidence_accuracy = float(
                (max_confidences >= float(output_baseline_source["atc_max_confidence_threshold"])).float().mean()
            )
            atc_negative_entropy_accuracy = float(
                (negative_entropies >= float(output_baseline_source["atc_negative_entropy_threshold"])).float().mean()
            )
            output_settings = config.get("output_baselines", {})
            mano_accuracy_score = _mano_score(
                logits,
                p=int(output_settings.get("mano_norm_order", 4)),
                eta=float(output_settings.get("mano_eta", 5.0)),
            )
            difference_of_confidences_accuracy = float(np.clip(
                float(output_baseline_source["source_accuracy"])
                + float(max_confidences.mean())
                - float(output_baseline_source["source_mean_confidence"]),
                0.0,
                1.0,
            ))
        gradient_norm = 0.0
        adaptation_seconds = 0.0
        action = "continue"

        if optimizer is not None:
            _synchronize(device)
            adaptation_start = time.perf_counter()
            original_lrs = [group["lr"] for group in optimizer.param_groups]
            if fault_active and scenario == "lr_spike":
                for group in optimizer.param_groups:
                    group["lr"] *= 40.0
            optimizer.zero_grad(set_to_none=True)
            reliable = entropy_tensor < float(config.get("sar_entropy_margin", 0.4)) * math.log(logits.shape[1])
            if method == "sar":
                first_loss = entropy_tensor[reliable].mean() if reliable.any() else entropy_tensor.mean()
            elif method == "cotta":
                with torch.no_grad():
                    views = int(config.get("cotta_augmentations", 2))
                    teacher_probabilities = teacher(x).softmax(1)
                    for view in range(views):
                        teacher_probabilities = teacher_probabilities + teacher(_light_augment(x, seed + 1009 * batch + view)).softmax(1)
                    teacher_probabilities = teacher_probabilities / (views + 1)
                first_loss = -(teacher_probabilities * logits.log_softmax(1)).sum(1).mean()
            elif method == "eata":
                margin = float(config.get("eata_entropy_margin", 0.4)) * math.log(logits.shape[1])
                keep = entropy_tensor < margin
                if redundancy_reference is not None and keep.any():
                    similarity = F.cosine_similarity(probabilities.detach(), redundancy_reference.unsqueeze(0), dim=1)
                    keep = keep & (similarity < float(config.get("eata_redundancy_threshold", 0.98)))
                if keep.any():
                    weights = torch.exp(margin - entropy_tensor[keep]).clamp(max=10.0)
                    first_loss = (weights * entropy_tensor[keep]).sum() / weights.sum()
                else:
                    first_loss = entropy_tensor.mean() * 0.0
                if fisher_batches > 0:
                    penalty = sum(
                        (((f / fisher_batches) * (parameter - reference).square()).sum()
                         for f, parameter, reference in zip(fisher, adaptive, source_adaptive)),
                        torch.zeros((), device=device),
                    )
                    first_loss = first_loss + float(config.get("eata_fisher_weight", 2000.0)) * penalty
            else:
                first_loss = entropy_tensor.mean()
            first_loss.backward()
            grad_square = sum(
                (p.grad.detach().float().norm() ** 2 for p in adaptive if p.grad is not None),
                torch.tensor(0.0, device=device),
            )
            gradient_norm = float(torch.sqrt(grad_square))
            if method == "sar":
                rho = float(config.get("sar_rho", 0.05))
                scale = rho / (math.sqrt(float(grad_square)) + 1e-12)
                perturbations = []
                with torch.no_grad():
                    for parameter in adaptive:
                        perturbation = parameter.grad * scale if parameter.grad is not None else torch.zeros_like(parameter)
                        parameter.add_(perturbation)
                        perturbations.append(perturbation)
                optimizer.zero_grad(set_to_none=True)
                perturbed_probabilities = model(x).softmax(1)
                perturbed_entropy = _entropy(perturbed_probabilities)
                second_loss = perturbed_entropy[reliable].mean() if reliable.any() else perturbed_entropy.mean()
                second_loss.backward()
                with torch.no_grad():
                    for parameter, perturbation in zip(adaptive, perturbations):
                        parameter.sub_(perturbation)
            if method == "eata":
                if batch < int(config.get("calibration_batches", 8)):
                    with torch.no_grad():
                        for slot, parameter in zip(fisher, adaptive):
                            if parameter.grad is not None:
                                slot.add_(parameter.grad.detach().square())
                    fisher_batches += 1
                with torch.no_grad():
                    mean_probabilities = probabilities.detach().mean(0)
                    redundancy_reference = (
                        mean_probabilities if redundancy_reference is None
                        else 0.9 * redundancy_reference + 0.1 * mean_probabilities
                    )
            optimizer.step()
            if method == "cotta":
                momentum = float(config.get("cotta_teacher_momentum", 0.999))
                restore = float(config.get("cotta_restore_probability", 0.01))
                with torch.no_grad():
                    for target, student in zip(teacher_adaptive, adaptive):
                        target.mul_(momentum).add_(student.detach(), alpha=1.0 - momentum)
                    for parameter, reference in zip(adaptive, source_adaptive):
                        mask = torch.rand_like(parameter) < restore
                        parameter[mask] = reference[mask]
            for group, lr in zip(optimizer.param_groups, original_lrs):
                group["lr"] = lr
            _synchronize(device)
            adaptation_seconds = time.perf_counter() - adaptation_start
        elif method in PROTOTYPE_METHODS:
            _synchronize(device)
            adaptation_start = time.perf_counter()
            rate = float(config.get("adapt_prototype_rate", 0.05))
            evidence = 40.0 if fault_active and scenario == "lr_spike" else 1.0
            with torch.no_grad():
                confidence = probabilities.max(1).values
                keep = confidence >= float(config.get("t3a_confidence", 0.5))
                if keep.any():
                    support = features.detach()[keep]
                    support = support / support.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    labels = prediction[keep]
                    weight = model.classifier.weight
                    for label in labels.unique():
                        prototype = support[labels == label].mean(0)
                        prototype = prototype / prototype.norm().clamp_min(1e-12)
                        # running support mean: the source row enters with weight 1/rate and is never evicted,
                        # so the classifier consolidates towards the prototypes instead of being replaced by them
                        share = evidence / (support_weight[label] + evidence)
                        support_weight[label] += evidence
                        scale = weight[label].norm()
                        weight[label].mul_(1.0 - share).add_(prototype * scale, alpha=share)
            _synchronize(device)
            adaptation_seconds = time.perf_counter() - adaptation_start

        _synchronize(device)
        telemetry_start = time.perf_counter()
        after = _flatten(monitored_parameters)
        update_ratio = float((after - before).norm() / before.norm().clamp_min(1e-12))
        weight_norm = float(after.norm())
        feature_mean = features.detach().mean(0).cpu()
        if reference_feature is None:
            reference_feature = feature_mean.clone()
        representation_drift = float((feature_mean - reference_feature).norm() / reference_feature.norm().clamp_min(1e-12))
        coverage = float(prediction.unique().numel() / logits.shape[1])
        prediction_change, previous_prediction_distribution = _prediction_distribution_change(
            prediction,
            previous_prediction_distribution,
            logits.shape[1],
        )
        score = {
            "entropy": float(entropy_tensor.mean().detach()),
            "update_ratio": update_ratio,
            "representation_drift": representation_drift,
            "class_coverage": coverage,
        }
        if batch < fault_batch:
            clean_scores.append(score)
        risk = 0.0
        if clean_scores:
            for key, sign in (("entropy", 1), ("update_ratio", 1), ("representation_drift", 1), ("class_coverage", -1)):
                history = np.asarray([item[key] for item in clean_scores])
                risk += max(0.0, sign * (score[key] - float(history.mean())) / (float(history.std()) + 1e-6))

        if method == "rdumb" and batch > 0 and batch % int(config["reset_period"]) == 0:
            model.load_state_dict(source_state)
            adaptive, optimizer = configure_tent(model, float(config["adapt_learning_rate"]))
            monitored_parameters = _monitored_parameters(model, adaptive)
            action, actions = "periodic_reset", actions + 1
        elif method == "guarded" and risk > float(config["guard_threshold"]):
            model.load_state_dict(source_state)
            adaptive, optimizer = configure_tent(model, float(config["adapt_learning_rate"]))
            monitored_parameters = _monitored_parameters(model, adaptive)
            action, actions = "risk_reset", actions + 1

        _synchronize(device)
        rank_start = time.perf_counter()
        effective_rank = _effective_rank(features)
        _synchronize(device)
        probe_seconds = time.perf_counter() - rank_start
        optimizer_state_norm = _optimizer_norm(optimizer)
        input_mean = float(x.mean())
        input_std = float(x.std())
        max_probability = float(probabilities.max(1).values.mean().detach())
        accuracy = float((prediction == y).float().mean())
        _synchronize(device)
        telemetry_seconds = pre_probe_seconds + (time.perf_counter() - telemetry_start)

        sequential_lcb = 0.0
        sequential_margin = -1.0
        sequential_alarm = 0
        sequential_seconds = 0.0
        if cs_enabled:
            _synchronize(device)
            sequential_start = time.perf_counter()
            if batch % cs_interval == 0:
                calibration_state = _sequential_calibration_state(model, calibration, config, device)
                cs_lambda = float(calibration_state["lambda_source"])
                cs_source_risk_upper = float(calibration_state["source_risk_upper"])
                cs_false_positive_upper = float(calibration_state["source_false_positive_upper"])
            test_uncertainty = (1.0 - probabilities.max(1).values).detach().cpu().numpy()
            cs_successes += int((test_uncertainty > cs_lambda).sum())
            cs_observations += len(test_uncertainty)
            cs_source_risk_sum += len(test_uncertainty) * cs_source_risk_upper
            cs_false_positive_sum += len(test_uncertainty) * cs_false_positive_upper
            exceedance_lcb = _sequential_lower_bound(
                cs_successes,
                cs_observations,
                float(sequential_source["alpha_test_exceedance"]),
            )
            average_false_positive_upper = cs_false_positive_sum / cs_observations
            average_source_risk_upper = cs_source_risk_sum / cs_observations
            sequential_lcb = max(0.0, exceedance_lcb - average_false_positive_upper)
            sequential_threshold = average_source_risk_upper + float(sequential_source["tolerance"])
            sequential_margin = sequential_lcb - sequential_threshold
            sequential_alarm = int(sequential_margin > 0)
            _synchronize(device)
            sequential_seconds = time.perf_counter() - sequential_start
        else:
            sequential_threshold = 1.0

        rows.append({
            "seed": seed,
            "method": method,
            "scenario": scenario,
            "batch": batch,
            "fault_active": int(fault_active),
            "action": action,
            "accuracy": accuracy,
            "input_mean": input_mean,
            "input_std": input_std,
            "entropy": score["entropy"],
            "max_probability": max_probability,
            "class_coverage": coverage,
            "prediction_change": prediction_change,
            "atc_max_confidence_accuracy": atc_max_confidence_accuracy,
            "atc_negative_entropy_accuracy": atc_negative_entropy_accuracy,
            "mano_accuracy_score": mano_accuracy_score,
            "difference_of_confidences_accuracy": difference_of_confidences_accuracy,
            "update_ratio": update_ratio,
            "gradient_norm": gradient_norm,
            "weight_norm": weight_norm,
            "representation_drift": representation_drift,
            "activation_participation_ratio": effective_rank,
            "optimizer_state_norm": optimizer_state_norm,
            "risk_rule": risk,
            "inference_seconds": inference_seconds,
            "adaptation_seconds": adaptation_seconds,
            "service_seconds": inference_seconds + adaptation_seconds,
            "probe_seconds": probe_seconds,
            "telemetry_seconds": telemetry_seconds,
            "telemetry_bytes": 8 * (len(EXTERNAL_FEATURES) + len(INTERNAL_FEATURES)),
            "sequential_risk_lcb": sequential_lcb,
            "sequential_risk_margin": sequential_margin,
            "sequential_risk_threshold": sequential_threshold,
            "sequential_risk_alarm": sequential_alarm,
            "sequential_monitor_seconds": sequential_seconds,
            "sequential_proxy_threshold": cs_lambda,
            "sequential_source_risk_upper": average_source_risk_upper if cs_enabled else cs_source_risk_upper,
            "sequential_source_false_positive_upper": average_false_positive_upper if cs_enabled else cs_false_positive_upper,
        })

    frame = pd.DataFrame(rows)
    baseline = float(frame.loc[frame.batch < fault_batch, "accuracy"].mean())
    degraded = frame["accuracy"].rolling(2, min_periods=1).mean() < max(0.10, baseline - float(config["drop_margin"]))
    injected = frame["fault_active"].astype(bool) & (frame["batch"] >= fault_batch + int(config["incident_delay"]))
    frame["incident"] = (degraded & injected).astype(int)
    horizon = int(config["future_horizon"])
    incident_values = frame["incident"].to_numpy()
    frame["future_incident"] = [int(incident_values[i : i + horizon + 1].max()) for i in range(len(frame))]
    return RunResult(frame, float(frame.accuracy.mean()), float(frame.accuracy.min()), actions)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 8) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = max(len(y), 1)
    result = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & (p < high if high < 1 else p <= high)
        if mask.any():
            result += mask.sum() / total * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return result


def lead_time_and_false_alarms(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    horizon: int,
) -> tuple[float, float, float]:
    values = frame.copy()
    values["alarm"] = probabilities >= threshold
    lead_times = []
    false = opportunities = 0
    detected = total_events = 0
    for _, group in values.groupby(["seed", "method", "scenario"], sort=False):
        incidents = group.index[group.incident.eq(1)].tolist()
        if incidents:
            total_events += 1
            onset = int(group.loc[incidents[0], "batch"])
            candidates = group.loc[
                (group.batch >= onset - horizon) & (group.batch <= onset) & group.alarm,
                "batch",
            ]
            if len(candidates):
                detected += 1
                lead_times.append(onset - int(candidates.iloc[0]))
            prewarning = group.loc[group.batch < onset - horizon, "alarm"]
            false += int(prewarning.sum())
            opportunities += len(prewarning)
        else:
            false += int(group.alarm.sum())
            opportunities += len(group)
    return (
        float(np.median(lead_times)) if lead_times else float("nan"),
        10000.0 * false / max(opportunities, 1),
        detected / max(total_events, 1),
    )


def normalize_by_calibration(
    frame: pd.DataFrame,
    features: list[str],
    calibration_batches: int,
) -> pd.DataFrame:
    normalized = frame.copy()
    for _, indices in frame.groupby("run_id", sort=False).groups.items():
        group = frame.loc[indices]
        calibration = group[group.batch < calibration_batches]
        means = calibration[features].mean()
        scales = calibration[features].std(ddof=0).replace(0, 1.0).fillna(1.0)
        normalized.loc[indices, features] = (group[features] - means) / (scales + 1e-8)
    return normalized


def event_scores(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    horizon: int,
    anchor_batch: int = 0,
) -> pd.DataFrame:
    """Create one equal-opportunity score per run.

    Incident runs use the registered pre-onset warning window. Non-incident runs
    use a window of identical length ending at the registered fault anchor. False
    alarms outside this comparison window are accounted for separately by
    ``lead_time_and_false_alarms``.
    """
    values = frame.copy()
    values["event_score"] = probabilities
    records = []
    for run_id, group in values.groupby("run_id", sort=False):
        metadata = {
            "seed": int(group.seed.iloc[0]),
            "method": group.method.iloc[0],
            "scenario": group.scenario.iloc[0],
            "cluster_id": f"seed{int(group.seed.iloc[0])}-{group.scenario.iloc[0]}",
        }
        incidents = group.loc[group.incident.eq(1), "batch"]
        if len(incidents):
            onset = int(incidents.iloc[0])
            window = group[(group.batch >= onset - horizon) & (group.batch <= onset)]
            records.append({"run_id": run_id, **metadata, "event_label": 1, "event_score": float(window.event_score.max())})
        else:
            window = group[(group.batch >= anchor_batch - horizon) & (group.batch <= anchor_batch)]
            records.append({"run_id": run_id, **metadata, "event_label": 0, "event_score": float(window.event_score.max())})
    return pd.DataFrame(records)


def _risk_proxy_ewma(frame: pd.DataFrame, alpha: float = 0.3) -> np.ndarray:
    """A label-free sequential baseline based on calibrated predictive uncertainty."""
    values = pd.Series(index=frame.index, dtype=float)
    proxy = frame["entropy"] - frame["max_probability"]
    for _, indices in frame.groupby("run_id", sort=False).groups.items():
        values.loc[indices] = proxy.loc[indices].ewm(alpha=alpha, adjust=False).mean()
    clipped = np.clip(values.to_numpy(), -30, 30)
    return 1.0 / (1.0 + np.exp(-clipped))


def _bootstrap_events(events: pd.DataFrame, draws: int = 1000) -> dict[str, float]:
    rng = np.random.default_rng(20260903)
    ap, auc = [], []
    cluster_values = events.cluster_id.to_numpy()
    clusters = np.unique(cluster_values)
    cluster_indices = [np.flatnonzero(cluster_values == cluster) for cluster in clusters]
    labels = events.event_label.to_numpy()
    scores = events.event_score.to_numpy()
    if np.unique(labels).size < 2:
        return {
            "event_auprc_ci_low": float("nan"),
            "event_auprc_ci_high": float("nan"),
            "event_auroc_ci_low": float("nan"),
            "event_auroc_ci_high": float("nan"),
        }
    for _ in range(draws):
        selected = rng.integers(0, len(clusters), len(clusters))
        take = np.concatenate([cluster_indices[index] for index in selected])
        y = labels[take]
        if np.unique(y).size < 2:
            continue
        score = scores[take]
        ap.append(average_precision_score(y, score))
        auc.append(roc_auc_score(y, score))
    if not ap:
        return {
            "event_auprc_ci_low": float("nan"),
            "event_auprc_ci_high": float("nan"),
            "event_auroc_ci_low": float("nan"),
            "event_auroc_ci_high": float("nan"),
        }
    return {
        "event_auprc_ci_low": float(np.quantile(ap, 0.025)),
        "event_auprc_ci_high": float(np.quantile(ap, 0.975)),
        "event_auroc_ci_low": float(np.quantile(auc, 0.025)),
        "event_auroc_ci_high": float(np.quantile(auc, 0.975)),
    }


def _sample_and_hold(frame: pd.DataFrame, feature: str, interval: int) -> pd.DataFrame:
    sampled = frame.copy()
    for _, indices in sampled.groupby("run_id", sort=False).groups.items():
        group = sampled.loc[indices]
        observed = group[feature].where(group.batch.mod(interval).eq(0)).ffill().bfill()
        sampled.loc[indices, feature] = observed
    return sampled


def paired_event_deltas(events: pd.DataFrame, reference: str = "external-only", draws: int = 2000) -> pd.DataFrame:
    scores = events.pivot(index="run_id", columns="monitor", values="event_score")
    metadata = events.drop_duplicates("run_id").set_index("run_id").loc[scores.index]
    labels = metadata["event_label"]
    clusters = metadata.cluster_id.unique()
    rng = np.random.default_rng(20260903)
    records = []
    for monitor in scores.columns:
        if monitor == reference:
            continue
        deltas = []
        for _ in range(draws):
            selected = clusters[rng.integers(0, len(clusters), len(clusters))]
            take = np.concatenate([np.flatnonzero(metadata.cluster_id.to_numpy() == cluster) for cluster in selected])
            y = labels.to_numpy()[take]
            if np.unique(y).size < 2:
                continue
            deltas.append(
                average_precision_score(y, scores[monitor].to_numpy()[take])
                - average_precision_score(y, scores[reference].to_numpy()[take])
            )
        records.append({
            "monitor": monitor,
            "reference": reference,
            "event_auprc_delta": float(np.mean(deltas)),
            "ci_low": float(np.quantile(deltas, 0.025)),
            "ci_high": float(np.quantile(deltas, 0.975)),
            "bootstrap_draws": len(deltas),
        })
    return pd.DataFrame(records)


def analyze(traces: pd.DataFrame, config: dict[str, Any], output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_features = EXTERNAL_FEATURES + INTERNAL_FEATURES
    normalized = normalize_by_calibration(traces, all_features, int(config["calibration_batches"]))
    development = normalized.seed.isin(config["development_seeds"])
    testing = normalized.seed.isin(config["test_seeds"])
    records = []
    prediction_records = []
    event_records = []
    operating_records = []
    monitor_features = {
        "risk-proxy-ewma": (None, 1),
        "external-only": (EXTERNAL_FEATURES, 1),
        "internal-only": (INTERNAL_FEATURES, 1),
        "combined-full": (EXTERNAL_FEATURES + INTERNAL_FEATURES, 1),
        "combined-minimal": (EXTERNAL_FEATURES + ["update_ratio", "representation_drift", "activation_participation_ratio"], 1),
        "combined-minimal-s5": (EXTERNAL_FEATURES + ["update_ratio", "representation_drift", "activation_participation_ratio"], 5),
        "combined-minimal-s10": (EXTERNAL_FEATURES + ["update_ratio", "representation_drift", "activation_participation_ratio"], 10),
    }
    if config.get("sequential_monitor", {}).get("enabled", False) and "sequential_risk_lcb" in normalized.columns:
        monitor_features = {"sequential-risk-cs": ("sequential", 1), **monitor_features}
    for name, (features, rank_interval) in monitor_features.items():
        monitor_frame = normalized if rank_interval == 1 else _sample_and_hold(normalized, "activation_participation_ratio", rank_interval)
        train = monitor_frame.loc[development]
        test = monitor_frame.loc[testing]
        if train.future_incident.nunique() < 2 or test.future_incident.nunique() < 2:
            raise RuntimeError("Both development and locked-test traces need positive and negative incidents")
        if features == "sequential":
            development_margin = train.sequential_risk_margin.clip(-30, 30).to_numpy()
            test_margin = test.sequential_risk_margin.clip(-30, 30).to_numpy()
            development_probability = 1.0 / (1.0 + np.exp(-development_margin))
            probability = 1.0 / (1.0 + np.exp(-test_margin))
        elif features is None:
            development_probability = _risk_proxy_ewma(train)
            probability = _risk_proxy_ewma(test)
        else:
            estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0))
            estimator.fit(train[features], train.future_incident)
            development_probability = estimator.predict_proba(train[features])[:, 1]
            probability = estimator.predict_proba(test[features])[:, 1]
        y = test.future_incident.to_numpy()
        negative_development = development_probability[train.future_incident.to_numpy() == 0]
        if features == "sequential":
            threshold = 0.5
        else:
            threshold = float(np.quantile(negative_development, 0.99))
        horizon = int(config["future_horizon"])
        lead, false_rate, detected_recall = lead_time_and_false_alarms(test, probability, threshold, horizon)
        service_column = "service_seconds" if "service_seconds" in test else "inference_seconds"
        service_seconds = max(float(test[service_column].sum()), 1e-9)
        overhead = 100 * float(test.probe_seconds.sum() / service_seconds)
        if "telemetry_seconds" in test:
            rank_seconds = float(test.probe_seconds.sum())
            non_rank_telemetry_seconds = max(float(test.telemetry_seconds.sum()) - rank_seconds, 0.0)
            scheduled_telemetry_seconds = non_rank_telemetry_seconds + rank_seconds / rank_interval
            telemetry_overhead = 100 * scheduled_telemetry_seconds / service_seconds
        else:
            telemetry_overhead = float("nan")
        sequential_overhead = (
            100 * float(test.sequential_monitor_seconds.sum() / service_seconds)
            if "sequential_monitor_seconds" in test else float("nan")
        )
        event_frame = event_scores(test, probability, horizon, int(config["fault_batch"]))
        event_y = event_frame.event_label.to_numpy()
        event_probability = event_frame.event_score.to_numpy()
        record = {
            "monitor": name,
            "event_auprc": average_precision_score(event_y, event_probability),
            "event_auroc": roc_auc_score(event_y, event_probability),
            "event_f1": f1_score(event_y, event_probability >= threshold),
            "window_auprc": average_precision_score(y, probability),
            "window_brier": float("nan") if features == "sequential" else brier_score_loss(y, probability),
            "window_ece": float("nan") if features == "sequential" else expected_calibration_error(y, probability),
            "threshold_at_development_budget": threshold,
            "median_lead_batches": lead,
            "detected_event_recall": detected_recall,
            "false_alarms_per_10000": false_rate,
            "rank_probe_overhead_percent": overhead / rank_interval if isinstance(features, list) and "activation_participation_ratio" in features else 0.0,
            "rank_sampling_interval": rank_interval if isinstance(features, list) and "activation_participation_ratio" in features else 0,
            "full_telemetry_overhead_percent": telemetry_overhead if isinstance(features, list) and any(feature in INTERNAL_FEATURES for feature in features) else 0.0,
            "sequential_monitor_overhead_percent": sequential_overhead if features == "sequential" else 0.0,
            "telemetry_bytes_per_batch": float(test.telemetry_bytes.mean()) if "telemetry_bytes" in test and isinstance(features, list) and any(feature in INTERNAL_FEATURES for feature in features) else 0.0,
            "n_batches": len(test),
            "n_positive": int(y.sum()),
            "n_events": len(event_frame),
            "n_incident_events": int(event_y.sum()),
        }
        record.update(_bootstrap_events(event_frame))
        records.append(record)
        if features == "sequential":
            operating_records.append({
                "monitor": name,
                "development_negative_quantile": float("nan"),
                "threshold": threshold,
                "detected_event_recall": detected_recall,
                "median_lead_batches": lead,
                "false_alarms_per_10000": false_rate,
                "event_f1": f1_score(event_y, event_probability >= threshold),
            })
            prediction_records.append(test[["run_id", "seed", "method", "scenario", "batch", "incident", "future_incident"]].assign(monitor=name, probability=probability))
            event_records.append(event_frame.assign(monitor=name))
            continue
        for quantile in (0.90, 0.95, 0.975, 0.99, 0.995):
            candidate_threshold = float(np.quantile(negative_development, quantile))
            candidate_lead, candidate_false_rate, candidate_recall = lead_time_and_false_alarms(
                test, probability, candidate_threshold, horizon
            )
            operating_records.append({
                "monitor": name,
                "development_negative_quantile": quantile,
                "threshold": candidate_threshold,
                "detected_event_recall": candidate_recall,
                "median_lead_batches": candidate_lead,
                "false_alarms_per_10000": candidate_false_rate,
                "event_f1": f1_score(event_y, event_probability >= candidate_threshold),
            })
        prediction_records.append(test[["run_id", "seed", "method", "scenario", "batch", "incident", "future_incident"]].assign(monitor=name, probability=probability))
        event_records.append(event_frame.assign(monitor=name))
    detector_metrics = pd.DataFrame(records)
    predictions = pd.concat(prediction_records, ignore_index=True)
    events = pd.concat(event_records, ignore_index=True)
    event_deltas = paired_event_deltas(events)
    operating_points = pd.DataFrame(operating_records)
    policy_metrics, policy_scenarios = analyze_policies(traces, config)
    diagnosis_metrics, diagnosis_predictions = diagnose_faults(normalized, config)
    method_transfer, scenario_transfer = analyze_transfer(normalized, config)
    detector_metrics.to_csv(output / "detector_metrics.csv", index=False)
    predictions.to_csv(output / "detector_predictions.csv", index=False)
    events.to_csv(output / "event_scores.csv", index=False)
    event_deltas.to_csv(output / "event_auprc_deltas.csv", index=False)
    operating_points.to_csv(output / "operating_points.csv", index=False)
    policy_metrics.to_csv(output / "policy_metrics.csv", index=False)
    policy_scenarios.to_csv(output / "policy_scenario_metrics.csv", index=False)
    diagnosis_metrics.to_csv(output / "diagnosis_metrics.csv", index=False)
    diagnosis_predictions.to_csv(output / "diagnosis_predictions.csv", index=False)
    method_transfer.to_csv(output / "method_transfer_metrics.csv", index=False)
    scenario_transfer.to_csv(output / "scenario_transfer_metrics.csv", index=False)
    _make_figures(traces.loc[testing].copy(), detector_metrics, policy_metrics, predictions, diagnosis_predictions, output / "figures")
    return detector_metrics, policy_metrics


def _monitor_probabilities(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0))
    estimator.fit(train[features], train.future_incident)
    return estimator.predict_proba(test[features])[:, 1]


def _transfer_block(train: pd.DataFrame, test: pd.DataFrame, config: dict[str, Any], label: str) -> list[dict[str, Any]]:
    event_frames = []
    records = []
    for monitor, features in {
        "external-only": EXTERNAL_FEATURES,
        "internal-only": INTERNAL_FEATURES,
        "combined-full": EXTERNAL_FEATURES + INTERNAL_FEATURES,
    }.items():
        probability = _monitor_probabilities(train, test, features)
        events = event_scores(test, probability, int(config["future_horizon"]), int(config["fault_batch"])).assign(monitor=monitor)
        stats = _bootstrap_events(events)
        y = events.event_label.to_numpy()
        score = events.event_score.to_numpy()
        event_auroc = roc_auc_score(y, score) if np.unique(y).size == 2 else float("nan")
        records.append({
            "held_out": label,
            "monitor": monitor,
            "event_auprc": average_precision_score(y, score),
            "event_auroc": event_auroc,
            "n_events": len(events),
            "n_incident_events": int(y.sum()),
            **stats,
        })
        event_frames.append(events)
    combined_events = pd.concat(event_frames, ignore_index=True)
    if combined_events.event_label.nunique() < 2:
        return records
    deltas = paired_event_deltas(combined_events, draws=1000)
    delta_map = deltas.set_index("monitor").to_dict(orient="index")
    for record in records:
        if record["monitor"] in delta_map:
            record.update({f"delta_{key}": value for key, value in delta_map[record["monitor"]].items() if key not in {"reference", "bootstrap_draws"}})
    return records


def analyze_transfer(normalized: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    development = normalized.seed.isin(config["development_seeds"])
    testing = normalized.seed.isin(config["test_seeds"])
    method_records = []
    for held_method in config["methods"]:
        train = normalized[development & normalized.method.ne(held_method)]
        test = normalized[testing & normalized.method.eq(held_method)]
        method_records.extend(_transfer_block(train, test, config, held_method))

    scenario_records = []
    benign = normalized.scenario.str.startswith("benign_")
    for held_scenario in [name for name in config["scenarios"] if not name.startswith("benign_")]:
        train = normalized[development & normalized.scenario.ne(held_scenario)]
        test = normalized[testing & (benign | normalized.scenario.eq(held_scenario))]
        scenario_records.extend(_transfer_block(train, test, config, held_scenario))
    return pd.DataFrame(method_records), pd.DataFrame(scenario_records)


def analyze_policies(traces: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = traces.copy()
    values["best_batch_accuracy"] = values.groupby(["seed", "scenario", "batch"])["accuracy"].transform("max")
    values["regret"] = values.best_batch_accuracy - values.accuracy
    values["is_action"] = values.action.ne("continue")
    values["false_action"] = values.is_action & values.incident.eq(0)
    records = []
    for run_id, group in values.groupby("run_id", sort=False):
        group = group.sort_values("batch")
        rolling = group.accuracy.rolling(5, min_periods=5).mean()
        worst_window = float(rolling.min()) if rolling.notna().any() else float(group.accuracy.min())
        incidents = group.loc[group.incident.eq(1), "batch"]
        recovery = float("nan")
        if len(incidents):
            onset = int(incidents.iloc[0])
            target = float(group.loc[group.batch < int(config["fault_batch"]), "accuracy"].mean()) - float(config["drop_margin"])
            candidates = group.loc[(group.batch >= onset) & (rolling >= target), "batch"]
            if len(candidates):
                recovery = float(candidates.iloc[0] - onset)
        records.append({
            "run_id": run_id,
            "seed": int(group.seed.iloc[0]),
            "method": group.method.iloc[0],
            "scenario": group.scenario.iloc[0],
            "mean_accuracy": float(group.accuracy.mean()),
            "worst_window_accuracy": worst_window,
            "cumulative_regret": float(group.regret.sum()),
            "incident_batches": int(group.incident.sum()),
            "actions": int(group.is_action.sum()),
            "false_actions": int(group.false_action.sum()),
            "recovery_batches": recovery,
        })
    run_metrics = pd.DataFrame(records)
    aggregate = run_metrics.groupby("method", as_index=False).agg(
        mean_accuracy=("mean_accuracy", "mean"),
        worst_window_accuracy=("worst_window_accuracy", "mean"),
        cumulative_regret=("cumulative_regret", "mean"),
        incident_batches=("incident_batches", "sum"),
        actions=("actions", "sum"),
        false_actions=("false_actions", "sum"),
        median_recovery_batches=("recovery_batches", "median"),
    )
    scenarios = run_metrics.groupby(["method", "scenario"], as_index=False).agg(
        mean_accuracy=("mean_accuracy", "mean"),
        cumulative_regret=("cumulative_regret", "mean"),
        incident_batches=("incident_batches", "sum"),
        actions=("actions", "sum"),
        false_actions=("false_actions", "sum"),
        median_recovery_batches=("recovery_batches", "median"),
    )
    return aggregate, scenarios


def diagnose_faults(normalized: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    fault_names = [name for name in config["scenarios"] if not name.startswith("benign_")]
    start = int(config["fault_batch"])
    stop = start + int(config["future_horizon"])
    window = normalized[normalized.scenario.isin(fault_names) & normalized.batch.between(start, stop)]
    incident_runs = normalized.groupby("run_id").incident.max()
    window = window[window.run_id.isin(incident_runs[incident_runs.eq(1)].index)]
    rows = []
    for run_id, group in window.groupby("run_id", sort=False):
        row = {"run_id": run_id, "seed": int(group.seed.iloc[0]), "scenario": group.scenario.iloc[0]}
        for feature in EXTERNAL_FEATURES + INTERNAL_FEATURES:
            row[feature] = float(group[feature].mean())
        rows.append(row)
    samples = pd.DataFrame(rows)
    records, predictions = [], []
    for name, features in {
        "external-only": EXTERNAL_FEATURES,
        "internal-only": INTERNAL_FEATURES,
        "combined-full": EXTERNAL_FEATURES + INTERNAL_FEATURES,
    }.items():
        train = samples[samples.seed.isin(config["development_seeds"])]
        test = samples[samples.seed.isin(config["test_seeds"])]
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0))
        estimator.fit(train[features], train.scenario)
        predicted = estimator.predict(test[features])
        labels = sorted(samples.scenario.unique())
        records.append({
            "monitor": name,
            "accuracy": accuracy_score(test.scenario, predicted),
            "macro_f1": f1_score(test.scenario, predicted, average="macro"),
            "n_test_events": len(test),
        })
        predictions.append(pd.DataFrame({"run_id": test.run_id, "truth": test.scenario, "prediction": predicted, "monitor": name}))
    return pd.DataFrame(records), pd.concat(predictions, ignore_index=True)


def _make_figures(test: pd.DataFrame, detectors: pd.DataFrame, policies: pd.DataFrame, predictions: pd.DataFrame, diagnosis: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.scatter(detectors.rank_probe_overhead_percent, detectors.event_auprc, s=55)
    label_offsets = {
        "internal-only": (-6, 10),
        "combined-full": (-6, -14),
        "combined-minimal": (-6, -2),
        "combined-minimal-s5": (5, 6),
        "combined-minimal-s10": (5, -10),
        "external-only": (5, 5),
        "risk-proxy-ewma": (5, -10),
    }
    for row in detectors.itertuples():
        align = "right" if row.rank_probe_overhead_percent > detectors.rank_probe_overhead_percent.median() else "left"
        offset = label_offsets.get(row.monitor, (-4, 4) if align == "right" else (4, 4))
        ax.annotate(row.monitor, (row.rank_probe_overhead_percent, row.event_auprc), xytext=offset, textcoords="offset points", fontsize=8, ha=align)
    ax.set(xlabel="Measured participation-ratio overhead (%)", ylabel="Locked-test event AUPRC", title="Probe cost versus detection utility")
    fig.tight_layout(); fig.savefig(folder / "probe_cost_utility.pdf"); fig.savefig(folder / "probe_cost_utility.png", dpi=180); plt.close(fig)

    representative = test[(test.method == "tent") & (~test.scenario.str.startswith("benign_"))].sort_values(["seed", "scenario", "batch"])
    if len(representative):
        incident_groups = representative.groupby(["seed", "scenario"], sort=False).incident.max()
        keys = incident_groups[incident_groups.eq(1)].index.tolist() or incident_groups.index.tolist()
        chosen_seed, chosen_scenario = keys[0]
        first = representative[(representative.seed == chosen_seed) & (representative.scenario == chosen_scenario)]
        fig, ax1 = plt.subplots(figsize=(7.2, 4.0))
        ax1.plot(first.batch, first.accuracy, label="accuracy", color="#1f77b4")
        ax1.plot(first.batch, first.entropy, label="entropy", color="#ff7f0e")
        ax2 = ax1.twinx(); ax2.plot(first.batch, first.update_ratio, label="update ratio", color="#2ca02c")
        incident_batches = first.loc[first.incident.eq(1), "batch"]
        if len(incident_batches): ax1.axvline(incident_batches.iloc[0], color="black", linestyle="--", label="incident onset")
        ax1.set(xlabel="Stream batch", ylabel="Behavioral/external signal", title="Representative incident timeline")
        ax2.set_ylabel("Internal update ratio")
        handles, labels = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax1.legend(handles + h2, labels + l2, fontsize=8, loc="lower left")
        fig.tight_layout(); fig.savefig(folder / "incident_timeline.pdf"); fig.savefig(folder / "incident_timeline.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.scatter(policies.actions, policies.mean_accuracy, s=70)
    for row in policies.itertuples():
        align = "right" if row.actions > policies.actions.median() else "left"
        offset = (-4, 4) if align == "right" else (4, 4)
        ax.annotate(row.method, (row.actions, row.mean_accuracy), xytext=offset, textcoords="offset points", fontsize=8, ha=align)
    ax.set(xlabel="Supervisor actions", ylabel="Mean stream accuracy", title="Stability--plasticity policy comparison")
    fig.tight_layout(); fig.savefig(folder / "policy_tradeoff.pdf"); fig.savefig(folder / "policy_tradeoff.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for monitor, group in predictions.groupby("monitor", sort=False):
        precision, recall, _ = precision_recall_curve(group.future_incident, group.probability)
        ax.plot(recall, precision, label=monitor)
    ax.set(xlabel="Window recall", ylabel="Window precision", title="Locked-test precision--recall curves")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder / "precision_recall.pdf"); fig.savefig(folder / "precision_recall.png", dpi=180); plt.close(fig)

    combined = diagnosis[diagnosis.monitor.eq("combined-full")]
    labels = sorted(set(combined.truth) | set(combined.prediction))
    matrix = confusion_matrix(combined.truth, combined.prediction, labels=labels)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    image = ax.imshow(matrix, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Predicted fault", ylabel="Injected fault", title="Held-out fault-family diagnosis")
    fig.colorbar(image, ax=ax, shrink=.8)
    fig.tight_layout(); fig.savefig(folder / "diagnosis_confusion.pdf"); fig.savefig(folder / "diagnosis_confusion.png", dpi=180); plt.close(fig)


def environment_record(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hostname": platform.node(),
    }


def run_suite(config_path: Path, output: Path) -> dict[str, Any]:
    with config_path.open() as handle:
        config = yaml.safe_load(handle)
    output.mkdir(parents=True, exist_ok=True)
    (output / "traces").mkdir(exist_ok=True)
    config_hash = canonical_hash(config)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    executing_core = Path(__file__).resolve()
    executed_core_copy = output / "executed_core.py"
    executed_core_copy.write_bytes(executing_core.read_bytes())
    execution_source = {
        "core_sha256": file_sha256(executed_core_copy),
        "config_file_sha256": file_sha256(config_path),
        "canonical_config_hash": config_hash,
    }
    (output / "execution_source.json").write_text(json.dumps(execution_source, indent=2))
    device = select_device(str(config["device"]))
    (output / "environment.json").write_text(json.dumps(environment_record(device), indent=2))
    set_seed(int(config["seed"]))
    train, test, model = load_data(config)
    calibration = None
    if config.get("sequential_monitor", {}).get("enabled", False):
        train, calibration = split_source_calibration(
            train,
            int(config.get("source_calibration_examples", 1000)),
            int(config["seed"]),
        )
    reuse = config.get("source_checkpoint")
    if reuse:
        # An additive extension of a locked study must adapt the same source model, not a retrained one.
        state = torch.load(Path(reuse), map_location="cpu")
        model.load_state_dict(state)
        source = model
    else:
        source = train_source(model, train, config, device)
    checkpoint = output / "source_model.pt"
    torch.save(source.state_dict(), checkpoint)
    if reuse:
        expected = config.get("source_checkpoint_sha256")
        digest = file_sha256(Path(reuse))
        if expected and digest != expected:
            raise ValueError(f"source checkpoint digest {digest} does not match registered {expected}")
        execution_source["reused_source_checkpoint"] = {"path": str(reuse), "sha256": digest}
        (output / "execution_source.json").write_text(json.dumps(execution_source, indent=2))
    source_accuracy = evaluate_accuracy(source, test, device)
    sequential_source = None
    if calibration is not None:
        sequential_source = prepare_sequential_monitor(source, calibration, config, device)
        (output / "sequential_monitor.json").write_text(json.dumps(sequential_source, indent=2))
    output_baseline_source = None
    if bool(config.get("output_baselines", {}).get("enabled", False)):
        if calibration is None:
            raise ValueError("Output baselines require held-out source calibration data")
        output_baseline_source = _output_baseline_calibration(source.to(device), calibration, device)
        (output / "output_baseline_calibration.json").write_text(
            json.dumps(output_baseline_source, indent=2)
        )
    frames = []
    ledger = []
    for seed in config["seeds"]:
        for method in config["methods"]:
            for scenario in config["scenarios"]:
                run_id = f"seed{seed}-{method}-{scenario}"
                started = time.time()
                result = run_trace(
                    source,
                    test,
                    method,
                    scenario,
                    int(seed),
                    config,
                    device,
                    calibration=calibration,
                    sequential_source=sequential_source,
                    output_baseline_source=output_baseline_source,
                )
                path = output / "traces" / f"{run_id}.csv"
                result.trace = result.trace.assign(config_hash=config_hash, run_id=run_id)
                result.trace.to_csv(path, index=False)
                frames.append(result.trace)
                ledger.append({
                    "run_id": run_id,
                    "status": "complete",
                    "seconds": time.time() - started,
                    "rows": len(result.trace),
                    "mean_accuracy": result.mean_accuracy,
                    "worst_accuracy": result.worst_accuracy,
                    "actions": result.actions,
                    "trace_sha256": file_sha256(path),
                    "config_hash": config_hash,
                })
    all_traces = pd.concat(frames, ignore_index=True)
    all_traces.to_csv(output / "all_traces.csv", index=False)
    pd.DataFrame(ledger).to_csv(output / "run_ledger.csv", index=False)
    (output / "LOCKED_EVALUATION").write_text("Locked-test analysis initiated after all configured traces completed.\n")
    detector_metrics, policy_metrics = analyze(all_traces, config, output)
    summary = {
        "status": "complete",
        "study": config["name"],
        "dataset": config["dataset"],
        "config_hash": config_hash,
        "core_sha256": execution_source["core_sha256"],
        "source_accuracy": source_accuracy,
        "source_model_sha256": file_sha256(checkpoint),
        "runs": len(ledger),
        "trace_rows": len(all_traces),
        "incident_rows": int(all_traces.incident.sum()),
        "best_monitor": detector_metrics.sort_values("event_auprc", ascending=False).iloc[0].to_dict(),
        "policy_metrics": policy_metrics.to_dict(orient="records"),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def analyze_existing(config_path: Path, trace_path: Path, output: Path) -> dict[str, Any]:
    """Run a versioned analysis without mutating a locked experiment directory."""
    with config_path.open() as handle:
        config = yaml.safe_load(handle)
    traces = pd.read_csv(trace_path)
    expected_hash = canonical_hash(config)
    observed_hashes = set(traces.config_hash.unique())
    if observed_hashes != {expected_hash}:
        raise RuntimeError(f"Trace/config mismatch: expected {expected_hash}, observed {observed_hashes}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))
    (output / "analysis_source.json").write_text(json.dumps({
        "trace_path": str(trace_path.resolve()),
        "trace_sha256": file_sha256(trace_path),
        "config_hash": expected_hash,
        "trace_rows": len(traces),
        "run_count": int(traces.run_id.nunique()),
    }, indent=2))
    detector_metrics, policy_metrics = analyze(traces, config, output)
    diagnosis_metrics = pd.read_csv(output / "diagnosis_metrics.csv")
    summary = {
        "status": "complete",
        "analysis_only": True,
        "config_hash": expected_hash,
        "trace_sha256": file_sha256(trace_path),
        "runs": int(traces.run_id.nunique()),
        "trace_rows": len(traces),
        "incident_rows": int(traces.incident.sum()),
        "best_monitor": detector_metrics.sort_values("event_auprc", ascending=False).iloc[0].to_dict(),
        "policy_metrics": policy_metrics.to_dict(orient="records"),
        "diagnosis_metrics": diagnosis_metrics.to_dict(orient="records"),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def verify_result(result: Path) -> dict[str, Any]:
    """Verify either a registered run directory or a derived analysis directory."""
    failures: list[str] = []
    if (result / "run_ledger.csv").exists():
        required = {
            "LOCKED_EVALUATION", "all_traces.csv", "detector_metrics.csv",
            "environment.json",
            "resolved_config.yaml", "run_ledger.csv", "source_model.pt", "summary.json",
        }
        missing = sorted(name for name in required if not (result / name).exists())
        failures.extend(f"missing registered output: {name}" for name in missing)
        ledger = pd.read_csv(result / "run_ledger.csv")
        ledger_columns = {"run_id", "status", "rows", "trace_sha256", "config_hash"}
        missing_columns = sorted(ledger_columns - set(ledger.columns))
        if missing_columns:
            failures.append(
                "registered-run verifier does not support this ledger schema; "
                f"missing columns: {', '.join(missing_columns)}. Use the documented dedicated verifier."
            )
            return {"status": "fail", "kind": "unsupported-run-schema", "checked_runs": len(ledger), "failures": failures}
        if ledger.run_id.nunique() != len(ledger):
            failures.append("run identifiers are not unique")
        if set(ledger.status) != {"complete"}:
            failures.append("ledger contains non-complete runs")
        for row in ledger.itertuples():
            path = result / "traces" / f"{row.run_id}.csv"
            if not path.exists():
                failures.append(f"missing trace: {row.run_id}")
            elif file_sha256(path) != row.trace_sha256:
                failures.append(f"trace digest mismatch: {row.run_id}")
        traces = pd.read_csv(result / "all_traces.csv")
        if len(traces) != int(ledger.rows.sum()):
            failures.append("aggregate row count does not match ledger")
        if traces.run_id.nunique() != len(ledger):
            failures.append("aggregate run count does not match ledger")
        if traces.isna().any().any():
            failures.append("aggregate trace contains missing values")
        if set(traces.config_hash.unique()) != set(ledger.config_hash.unique()):
            failures.append("trace and ledger configuration hashes differ")
        if (result / "resolved_config.yaml").exists():
            with (result / "resolved_config.yaml").open() as handle:
                config = yaml.safe_load(handle)
            expected_hash = canonical_hash(config)
            if set(ledger.config_hash.unique()) != {expected_hash}:
                failures.append("resolved configuration hash does not match ledger")
            expected_runs = len(config["seeds"]) * len(config["methods"]) * len(config["scenarios"])
            if len(ledger) != expected_runs:
                failures.append(f"ledger has {len(ledger)} runs; configuration requires {expected_runs}")
            if not (ledger.rows == int(config["stream_batches"])).all():
                failures.append("one or more traces have the wrong configured row count")
            if config.get("sequential_monitor", {}).get("enabled", False) and not (result / "sequential_monitor.json").exists():
                failures.append("missing sequential-monitor calibration record")
            if config.get("sequential_monitor", {}).get("enabled", False):
                if not (result / "execution_source.json").exists() or not (result / "executed_core.py").exists():
                    failures.append("missing v2 execution-source binding")
                else:
                    execution = json.loads((result / "execution_source.json").read_text())
                    if execution.get("canonical_config_hash") != expected_hash:
                        failures.append("execution-source configuration hash mismatch")
                    if execution.get("core_sha256") != file_sha256(result / "executed_core.py"):
                        failures.append("executed core digest mismatch")
        if (result / "summary.json").exists():
            summary = json.loads((result / "summary.json").read_text())
            if summary.get("status") != "complete":
                failures.append("summary status is not complete")
            if int(summary.get("runs", -1)) != len(ledger):
                failures.append("summary run count does not match ledger")
        kind = "registered-run"
        checked = len(ledger)
    elif (result / "analysis_source.json").exists():
        source = json.loads((result / "analysis_source.json").read_text())
        path = Path(source["trace_path"])
        if not path.exists():
            failures.append("analysis source trace does not exist")
        elif file_sha256(path) != source["trace_sha256"]:
            failures.append("analysis source trace digest mismatch")
        required = {
            "detector_metrics.csv", "detector_predictions.csv", "event_scores.csv",
            "event_auprc_deltas.csv", "operating_points.csv", "diagnosis_metrics.csv",
            "policy_metrics.csv", "method_transfer_metrics.csv", "scenario_transfer_metrics.csv",
            "summary.json",
        }
        missing = sorted(name for name in required if not (result / name).exists())
        failures.extend(f"missing analysis output: {name}" for name in missing)
        kind = "derived-analysis"
        checked = int(source["run_count"])
    else:
        failures.append("directory is neither a registered run nor a derived analysis")
        kind = "unknown"
        checked = 0
    return {"status": "pass" if not failures else "fail", "kind": kind, "checked_runs": checked, "failures": failures}
