"""Streaming dataset and transfer learning architectures."""
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

from retinaiq.images import decode, normalize, prepare
from retinaiq.study import FEATURES


def fit_clinical(frame):
    values = frame[FEATURES]
    median = values.median().fillna({"age": 55., "hba1c": 6.8})
    filled = values.fillna(median)
    return {"median": median.tolist(), "mean": filled.mean().tolist(),
            "scale": filled.std(ddof=0).replace(0, 1).tolist()}


def transform_clinical(values, scaler):
    array = np.asarray(values, dtype=np.float32)
    filled = np.where(np.isnan(array), scaler["median"], array)
    return ((filled - scaler["mean"]) / scaler["scale"]).astype(np.float32)


class Retinas(Dataset):
    def __init__(self, frame, raw, config, scaler, augment=False):
        self.rows = frame.to_dict("records")
        self.raw = Path(raw)
        self.config = config
        self.scaler = scaler
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        size = self.config["size"]
        pixels, _ = prepare(decode(self.raw / "train_images" / row["file"]),
                            size, self.config["enhanced"])
        if self.augment:
            if random.random() < .5:
                pixels = cv2.flip(pixels, 1)
            matrix = cv2.getRotationMatrix2D((size/2, size/2), random.uniform(-12, 12), 1)
            pixels = cv2.warpAffine(pixels, matrix, (size, size), borderMode=cv2.BORDER_REFLECT_101)
            pixels = np.clip(pixels.astype(np.float32) * random.uniform(.88, 1.12), 0, 255).astype(np.uint8)
        clinical = transform_clinical([row[key] for key in FEATURES], self.scaler)
        return torch.from_numpy(normalize(pixels)), torch.from_numpy(clinical), row["diagnosis"]


BACKBONES = {
    "mobile": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights, 576),
    "efficient": (models.efficientnet_b0, models.EfficientNet_B0_Weights, 1280),
    "resnet": (models.resnet50, models.ResNet50_Weights, 2048),
}


class RetinaNet(nn.Module):
    def __init__(self, backbone, multimodal=False, pretrained=False):
        super().__init__()
        constructor, weights, features = BACKBONES[backbone]
        base = constructor(weights=weights.DEFAULT if pretrained else None)
        self.encoder = nn.Sequential(*list(base.children())[:-2]) if backbone == "resnet" else base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.clinical = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Dropout(.1)) if multimodal else None
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(features + (16 if multimodal else 0), 5))
        self.frozen = False

    def freeze(self, selective=False):
        self.frozen = not selective
        self.encoder.requires_grad_(False)
        if selective:
            self.encoder[-1].requires_grad_(True)
        return self

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.encoder.eval()
            if not self.frozen:
                self.encoder[-1].train()
        return self

    def forward(self, image, clinical):
        features = self.pool(self.encoder(image)).flatten(1)
        if self.clinical is not None:
            features = torch.cat((features, self.clinical(clinical)), dim=1)
        return self.head(features)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = RetinaNet(config["backbone"], config["multimodal"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint
