import torch.nn as nn
import segmentation_models_pytorch as smp

NUM_CLASSES = 4
IGNORE = 255

def build_model(cfg, pretrained=True):
    kw = dict(
        encoder_name=cfg["encoder"],
        encoder_weights=cfg["encoder_weights"] if pretrained else None,
        in_channels=3,
        classes=NUM_CLASSES
    )
    if cfg["arch"] == "deeplabv3plus":
        return smp.DeepLabV3Plus(**kw)
    if cfg["arch"] == "unet":
        return smp.Unet(**kw)
    raise ValueError(f"Unsupported architecture: {cfg['arch']}")

class ComboLoss(nn.Module):
    def __init__(self, weights, dice_weight=0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE)
        self.dw = dice_weight
        self.dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE, from_logits=True) if dice_weight > 0 else None

    def forward(self, logits, y):
        loss = self.ce(logits, y)
        return loss + self.dw * self.dice(logits, y) if self.dice is not None else loss
