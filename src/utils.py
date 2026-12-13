import json
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed=42):
    """Фиксирует случайность"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Возвращает 'cuda', если доступен GPU, нет - 'cpu'"""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_classes(df):
    """Возвращает отсортированный список названий классов из таблицы"""
    return sorted(df["class_name"].unique())


def save_classes(classes, path):
    """Сохраняет список классов в json-файл"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)


def load_classes(path):
    """Читает список классов из json-файла"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_full_path(data_root, rel_path):
    """Корень датасета + относительный путь из CSV"""
    return Path(data_root) / rel_path


def compute_class_weights(train_df, classes):
    """Веса для каждого класса (чем реже класс, тем больше вес)"""
    counts = train_df["class_name"].value_counts()
    total = len(train_df)
    n_classes = len(classes)
    weights = []
    for name in classes:
        weights.append(total / (n_classes * counts[name]))
    return weights
