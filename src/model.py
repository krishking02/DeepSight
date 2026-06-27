import torch
import torch.nn as nn
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

class AttentionPool(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_features, 128), nn.Tanh(), nn.Linear(128, 1)
        )
    def forward(self, x):
        B, C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)
        weights = torch.softmax(self.attn(x_flat), dim=1)
        return (x_flat * weights).sum(1)

class DeepSight(nn.Module):
    def __init__(self, num_classes=3, dropout=0.4):
        super().__init__()
        backbone = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        in_features = backbone.classifier[1].in_features
        self.attn_pool = AttentionPool(in_features)
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(512, 256),         nn.SiLU(), nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.attn_pool(self.features(x)))
