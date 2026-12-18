import cv2
import torch
from torch.utils.data import Dataset, DataLoader

from src.utils import get_full_path
from src.preprocess import get_train_transform, get_val_transform

class PlantDataset(Dataset):
    """Отдает по индексу пару: (изображение-тензор, номер класса)"""

    def __init__(self, df, data_root, class_to_idx, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = get_full_path(self.data_root, row["path"])

        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(f"Не удалось прочитать файл: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        label = self.class_to_idx[row["class_name"]]
        return image, label

def get_dataloaders(train_df, val_df, test_df, data_root, classes,
                    batch_size=64, num_workers=2):
    """Собирает 3 загрузчика train, val, test"""
    class_to_idx = {name: i for i, name in enumerate(classes)}

    train_ds = PlantDataset(train_df, data_root, class_to_idx, get_train_transform())
    val_ds = PlantDataset(val_df, data_root, class_to_idx, get_val_transform())
    test_ds = PlantDataset(test_df, data_root, class_to_idx, get_val_transform())

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                      num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader