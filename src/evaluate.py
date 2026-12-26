import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)

from src.utils import get_device, load_classes, get_full_path
from src.dataset import get_dataloaders
from src.model import load_model

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="тест запускается один раз в самом конце")
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--classes-path", default="models/classes.json")
    p.add_argument("--output-dir", default="reports/eval")
    p.add_argument("--model-name", default="efficientnet_b0")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()

@torch.no_grad()
def get_predictions(model, loader, device):
    """Делает предсказания на всех картинках
    Возвращает gt, предсказанный класс и уверенность"""
    all_labels, all_preds, all_conf = [], [], []
    for images, labels in loader:
        probs = torch.softmax(model(images.to(device)), dim=1)
        conf, preds = probs.max(dim=1)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_conf.extend(conf.cpu().tolist())
    return np.array(all_labels), np.array(all_preds), np.array(all_conf)

def wilson_interval(k, n, z=1.96):
    """95% доверительный интервал Уилсона (Wilson score interval) для доли (k успехов из n)"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + (z ** 2 / n)
    centre = (p + (z ** 2 / (2 * n))) / denom
    half = z * np.sqrt(((p * (1 - p)) / n) + (z ** 2 / (4 * n ** 2))) / denom
    return centre - half, centre + half

def crop_of(class_name):
    """ 'Tomato___Late_blight' -> 'Tomato' """
    return class_name.split("___")[0]

def per_class_table(labels, preds, classes, cm):
    """Возвращает таблицу с метриками (recall, precision, f1, доверительный интервал),
    рассчитанными по каждому классу отдельно"""
    n = len(classes)
    p, r, f, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(n)), zero_division=0)
    rows = []
    for i, name in enumerate(classes):
        low, high = wilson_interval(cm[i, i], support[i])
        rows.append({"class_name": name, "crop": crop_of(name),
                     "precision": p[i], "recall": r[i], "f1": f[i],
                     "support": int(support[i]),
                     "recall_ci_low": low, "recall_ci_high": high})

    return pd.DataFrame(rows).sort_values("recall").reset_index(drop=True)

def per_crop_table(labels, preds, classes):
    """Возвращает таблицу с метриками (accuracy, macro_f1),
    рассчитанными по культуре"""
    df = pd.DataFrame({"true": labels, "pred": preds})
    df["true_crop"] = [crop_of(classes[i]) for i in df.true]
    df["pred_crop"] = [crop_of(classes[i]) for i in df.pred]
    rows = []
    for crop, g in df.groupby("true_crop"):
        crop_ids = [i for i, c in enumerate(classes) if crop_of(c) == crop]
        rows.append({
            "crop": crop,
            "n_images": len(g),
            "accuracy": (g.true == g.pred).mean(),
            "macro_f1": f1_score(g.true, g.pred, labels=crop_ids,
                                 average="macro", zero_division=0),
            "crop_correct": (g.true_crop == g.pred_crop).mean()
        })
    return pd.DataFrame(rows).sort_values("accuracy")

def top_confused_pairs(cm, classes, top=10):
    """Возвращает таблицу с топ-10 парами классов, которые модель путает"""
    rows = []
    for i in range(len(classes)): # i = gt
        for j in range(len(classes)): # j = pred
            if i != j and cm[i, j] > 0:
                rows.append({
                    "true_class": classes[i],
                    "pred_class": classes[j],
                    "count" : int(cm[i, j]),
                    "share_of_true_class": cm[i, j] / cm[i].sum()
                })

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    return df.sort_values("count", ascending=False).head(top).reset_index(drop=True)

def plot_confusion_matrix(cm, classes, out_path):
    """Матрица ошибок, нормированная по строкам.
    На диагонали - recall каждого класса"""
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=6)
    ax.set_yticklabels(classes, fontsize=6)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок (доля от истинного класса)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def save_error_examples(errors_df, data_root, out_path, n=12):
    """Картинки самых уверенных ошибок"""
    errors_df = errors_df.sort_values("confidence", ascending=False).head(n)
    if len(errors_df) == 0:
        print("Нет ошибок")
        return
    cols = 4
    rows = int(np.ceil(len(errors_df) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, errors_df.iterrows()):
        img = cv2.imread(str(get_full_path(data_root, r["path"])))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f"истина: {r['true_class']}\n"
                     f"предсказано: {r['pred_class']} ({r['confidence']:.2f})",
                     fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main():
    args = parse_args()
    device = get_device()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Оценка на выборке: {args.split} | device: {device}")

    classes = load_classes(args.classes_path)
    splits = Path(args.splits_dir)
    train_df = pd.read_csv(splits / "train.csv")
    val_df = pd.read_csv(splits / "val.csv")
    test_df = pd.read_csv(splits / "test.csv")

    _, val_loader, test_loader = get_dataloaders(
        train_df, val_df, test_df, args.data_root, classes, batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    loader, df = (val_loader, val_df) if args.split == "val" else (test_loader, test_df)
    df = df.reset_index(drop=True)

    model = load_model(args.weights, args.model_name, len(classes), device)
    labels, preds, conf = get_predictions(model, loader, device)

    # проверка совпадают ли по порядку картинки (пути) с предсказаниями
    class_to_idx = {name: i for i, name in enumerate(classes)}
    expected = df.class_name.map(class_to_idx).values
    assert len(expected) == len(labels), "Число картинок не совпадает с CSV"
    assert (expected == labels).all(), "Порядок предсказаний не совпадает с CSV"

    # общие метрики
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(classes))))

    # таблицы
    per_class = per_class_table(labels, preds, classes, cm)
    per_crop = per_crop_table(labels, preds, classes)
    pairs = top_confused_pairs(cm, classes)

    wrong = labels != preds
    errors = pd.DataFrame({
        "path": df.path[wrong].values,
        "true_class": [classes[i] for i in labels[wrong]],
        "pred_class": [classes[i] for i in preds[wrong]],
        "confidence": conf[wrong],
    })

    per_class.to_csv(out_dir / "per_class.csv", index=False)
    per_crop.to_csv(out_dir / "per_crop.csv", index=False)
    pairs.to_csv(out_dir / "top_confused_pairs.csv", index=False)
    errors.to_csv(out_dir / "errors.csv", index=False)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / "confusion_matrix.csv")
    pd.DataFrame({
        "path": df.path,
        "true": [classes[i] for i in labels],
        "pred": [classes[i] for i in preds],
        "confidence": conf}).to_csv(out_dir / "predictions.csv", index=False)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "split": args.split,
            "n_images": int(len(labels)),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "n_errors": int(wrong.sum())
        }, f, indent=2)
    plot_confusion_matrix(cm, classes, out_dir / "confusion_matrix.png")
    save_error_examples(errors, args.data_root, out_dir / "error_examples.png")

    # Краткий вывод
    print(f"\nКартинок: {len(labels)} | accuracy {acc:.4f} | macro-F1 {macro_f1:.4f} "
          f"| ошибок {int(wrong.sum())}")
    print("\nСамые слабые классы по recall:")
    print(per_class.head(5)[["class_name", "recall", "recall_ci_low",
                             "recall_ci_high", "support"]].to_string(index=False))
    print("\nПо культурам:")
    print(per_crop.to_string(index=False))
    print("\nСамые частые путаницы:")
    print(pairs.head(5).to_string(index=False))
    print(f"\nВсё сохранено в {out_dir}")

if __name__ == "__main__":
    main()








        