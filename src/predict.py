import cv2, torch
import numpy as np
from PIL import Image
from src.model import build_model
from src.dataset import to_tensor, CLASSES

PALETTE = np.array([,    # soil,  # bedrock,  # sand
    [220, 20, 60]     # big rock
], dtype=np.uint8)

def predict_image(image_path, ckpt_path, device="cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["cfg"], pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    img = np.array(Image.open(image_path).convert("RGB"))
    orig_hw = img.shape[:2]
    res = cv2.resize(img, (256, 256))
    with torch.no_grad():
        pred = model(to_tensor(res).unsqueeze(0).to(device)).argmax(1).squeeze(0).cpu().numpy()
    pred = cv2.resize(pred.astype(np.uint8), (orig_hw[1], orig_hw[0]), interpolation=cv2.INTER_NEAREST)
    color_mask = PALETTE[pred]
    return pred, color_mask
