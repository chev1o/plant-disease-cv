import timm 
import torch

def create_model(model_name="efficientnet_b0", num_classes=27, pretrained=True):
    """Создает сеть с последним слоем классификатора под наше количество классов"""
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model

def freeze_backbone(model):
    """Фаза 1: обучается только последний слой (классификатор)"""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True

def unfreeze_all(model):
    """Фаза 2 : обучается вся сеть"""
    for param in model.parameters():
        param.requires_grad = True

def count_trainable_params(model):
    """Возвращает количество обучаемых параметров"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_model(model, path):
    """Сохраняет только веса модели"""
    torch.save(model.state_dict(), path)

def load_model(path, model_name="efficientnet_b0", num_classes=27, device="cpu"):
    """Создает новую сеть и загружает в нее сохраненные веса"""
    model = create_model(model_name, num_classes, pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model