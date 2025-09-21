# model_def.py

import torch
import torch.nn as nn
from torchvision import models

def build_model(num_classes, pretrained=False, dropout=0.5):
    """
    Build a ResNet50-based classifier for the given number of classes.

    Args:
        num_classes (int): Number of output classes
        pretrained (bool): Whether to load pretrained ResNet50 weights
        dropout (float): Dropout rate before the final layer

    Returns:
        torch.nn.Module: The constructed model
    """
    # Load ResNet50 backbone
    model = models.resnet50(pretrained=pretrained)
    in_features = model.fc.in_features

    # Replace the classifier
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model
