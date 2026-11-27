import torch
import torch.nn as nn


def _cbr(cin, cout):
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class BrahmiCNN(nn.Module):
    """Compact CNN for 48x48 grayscale character images (sized to train fast on CPU)."""

    def __init__(self, num_classes: int, widths=(16, 32, 64, 128)):
        super().__init__()
        a, b, c, d = widths
        self.features = nn.Sequential(
            *_cbr(1, a), nn.MaxPool2d(2),                                   # 24x24
            *_cbr(a, b), *_cbr(b, b), nn.MaxPool2d(2), nn.Dropout(0.1),     # 12x12
            *_cbr(b, c), *_cbr(c, c), nn.MaxPool2d(2), nn.Dropout(0.2),     # 6x6
            *_cbr(c, d), nn.AdaptiveAvgPool2d(2),                           # 2x2
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(d * 4, 256), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def to_tensor(batch_uint8) -> torch.Tensor:
    """(N, H, W) uint8 numpy -> (N, 1, H, W) float tensor in [0, 1]."""
    return torch.from_numpy(batch_uint8).float().unsqueeze(1) / 255.0
