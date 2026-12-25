import timm
import torch.nn as nn
import torch.nn.functional as F


class Embedder(nn.Module):
    """ResNet-18 on 1-channel height maps -> L2-normalised embedding."""

    def __init__(self, dim=128, pretrained=False):
        super().__init__()
        self.net = timm.create_model(
            "resnet18", pretrained=pretrained, in_chans=1, num_classes=dim
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def contrastive_loss(ea, eb, same, margin=1.0):
    """Same gun: pull together. Different gun: push apart until distance >= margin."""
    d = F.pairwise_distance(ea, eb)
    return (same * d**2 + (1 - same) * F.relu(margin - d) ** 2).mean()