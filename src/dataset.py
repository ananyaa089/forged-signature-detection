"""
PyTorch Dataset for loading signature image pairs.

Preprocessing follows what's standard for offline signature verification
(similar to SigNet / Dey et al. 2017):
  1. Load as grayscale
  2. Resize to a fixed size (155 x 220 -- signature aspect ratio, not square)
  3. Invert so background=0 and ink=high value (signatures are mostly
     blank background; this makes the "signal" the non-zero pixels, which
     convolutional filters pick up on more easily)
  4. Scale to [0, 1] and normalize
"""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_HEIGHT = 155
IMG_WIDTH = 220

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor(),               # -> [0,1], shape (1,H,W)
    transforms.Lambda(lambda x: 1.0 - x),  # invert: ink becomes high value
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


class SignaturePairDataset(Dataset):
    def __init__(self, csv_path, transform=preprocess):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_a = Image.open(row["img_a"]).convert("RGB")
        img_b = Image.open(row["img_b"]).convert("RGB")

        if self.transform:
            img_a = self.transform(img_a)
            img_b = self.transform(img_b)

        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return img_a, img_b, label
