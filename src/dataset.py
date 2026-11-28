import random, cv2, torch
import numpy as np
from torch.utils.data import Dataset

CLASSES = ["soil", "bedrock", "sand", "big rock"]
NUM_CLASSES = 4
IGNORE = 255
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
_MEAN_T = torch.tensor(MEAN).view(3, 1, 1)
_STD_T = torch.tensor(STD).view(3, 1, 1)

def to_tensor(img_u8):
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1).float() / 255.0
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    return (x - _MEAN_T) / _STD_T

class Augment:
    def __init__(self, p_flip=0.5, rot_deg=10, p_rot=0.3, p_color=0.6, brightness=0.2, contrast=0.2):
        self.p_flip, self.rot_deg, self.p_rot, self.p_color, self.b, self.c = (
            p_flip, rot_deg, p_rot, p_color, brightness, contrast
        )

    def __call__(self, img, lab):
        h, w = lab.shape
        if random.random() < self.p_flip:
            img, lab = img[:, ::-1], lab[:, ::-1]
        img, lab = np.ascontiguousarray(img), np.ascontiguousarray(lab)
        if self.rot_deg and random.random() < self.p_rot:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-self.rot_deg, self.rot_deg), 1.0)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            lab = cv2.warpAffine(lab, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
            if img.ndim == 2:
                img = img[..., None]
        if random.random() < self.p_color:
            a = 1 + random.uniform(-self.c, self.c)
            bshift = random.uniform(-self.b, self.b) * 255
            img = np.clip(img.astype(np.float32) * a + bshift, 0, 255).astype(np.uint8)
        return img, lab

class CachedSeg(Dataset):
    def __init__(self, ip, lp, positions, augment=None):
        self.ip, self.lp, self.pos, self.aug, self.X = ip, lp, np.asarray(positions), augment, None

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, k):
        if self.X is None:
            self.X, self.Y = np.load(self.ip, mmap_mode="r"), np.load(self.lp, mmap_mode="r")
        p = self.pos[k]
        img, lab = np.array(self.X[p]), np.array(self.Y[p])
        if self.aug is not None:
            img, lab = self.aug(img, lab)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64))
