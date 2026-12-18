import albumentations as A
from albumentations.pytorch import ToTensorV2

# mean, std, size ImageNet, на кот предобучена EfficientNet
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224


def get_train_transform():
    """Преобразования для обучения со случайными изменениями"""
    return A.Compose([
            A.Resize(height=IMG_SIZE, width=IMG_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])


def get_val_transform():
    """Для валидации, теста и API без случайности"""
    return A.Compose([
            A.Resize(height=IMG_SIZE, width=IMG_SIZE),
            A.Normalize(mean=MEAN, std=STD),
            ToTensorV2(),
        ])
