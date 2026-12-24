import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

from src.utils import set_seed, get_device, load_classes, compute_class_weights
from src.dataset import get_dataloaders
from src.model import (create_model, freeze_backbone, unfreeze_all,
                       count_trainable_params, save_model)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--splits-dir", default="splits")
    p.add_argument("--classes-path", default="models/classes.json")
    p.add_argument("--output-dir", default="outputs/run")
    p.add_argument("--model-name", default="efficientnet_b0")
    p.add_argument("--epochs-head", type=int, default=3)
    p.add_argument("--epochs-finetune", type=int, default=15)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="быстрая проверка (маленькое количество картинок, по 1 эпохе)")
    return p.parse_args()

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Одна эпоха обучения, возвращает среднюю ошибку"""

    model.train()
    total_loss, n = 0.0, 0

    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        n += images.size(0)

    return total_loss / n

@torch.no_grad()
def validate(model, loader, criterion, device):
    """Валидация, возвращает loss, accuracy, macro-F1"""

    model.eval()
    total_loss, n = 0.0, 0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        n += images.size(0)
        all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / n
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    return total_loss / n, acc, macro_f1

def run_phase(phase_name, model, train_loader, val_loader, criterion, optimizer,
              scheduler, epochs, patience, device, best_f1, best_path, history):
    """Одна фаза обучения с ранней остановкой
    Возвращает лучший f1"""

    no_improve = 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()

        history.append({"phase": phase_name, "epoch": epoch,
                        "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_f1": val_f1})
        print(f"[{phase_name}] epoch {epoch}/{epochs} | "
              f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | "
              f"val_acc: {val_acc:.4f} | val_f1: {val_f1:.4f} | "
              f"Time: {time.time() - start:.0f} sec")

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_model(model, best_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Ранняя остановка: {patience} эпох без улучшения")
                break
    return best_f1

def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"

    train_df = pd.read_csv(Path(args.splits_dir) / "train.csv")
    val_df = pd.read_csv(Path(args.splits_dir) / "val.csv")
    test_df = pd.read_csv(Path(args.splits_dir) / "test.csv")
    classes = load_classes(args.classes_path)

    weights = torch.tensor(compute_class_weights(train_df, classes), dtype=torch.float32).to(device)

    if args.quick:
        train_df = train_df.sample(100, random_state=args.seed)
        val_df = val_df.sample(50, random_state=args.seed)
        args.epochs_head, args.epochs_finetune = 1, 1
        args.batch_size, args.num_workers = 16, 0
        print("Быстрый режим. 100 train, 50 val, 1 epoch")

    train_loader, val_loader, _ = get_dataloaders(train_df, val_df, test_df, args.data_root, classes,
                                                  batch_size=args.batch_size, num_workers=args.num_workers)

    model = create_model(args.model_name, len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    history = []
    best_f1 = -1.0

    # phase 1
    freeze_backbone(model)
    print("Фаза 1, обучаемых параметров:", count_trainable_params(model))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr_head, weight_decay=1e-4)
    best_f1 = run_phase("head", model, train_loader, val_loader, criterion,
                        optimizer, None, args.epochs_head, args.patience, device,
                        best_f1, best_path, history)

    # phase 2
    model.load_state_dict(torch.load(best_path,  map_location=device))
    unfreeze_all(model)
    print("Фаза 2, обучаемых параметров:", count_trainable_params(model))
    optimizer = torch.optim.AdamW(model.parameters(),
                                      lr=args.lr_finetune, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_finetune)
    best_f1 = run_phase("finetune", model, train_loader, val_loader, criterion,
                            optimizer, scheduler, args.epochs_finetune, args.patience, device,
                            best_f1, best_path, history)

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    print(f"Best val macro-f1: {best_f1:.4f}")
    print("Weights:", best_path)


if __name__ == "__main__":
    main()

