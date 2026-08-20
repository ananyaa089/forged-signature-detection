"""
Loads a trained Siamese checkpoint and exposes a simple verify(img_a, img_b)
function: given two signature images (a trusted reference and a candidate
to check), returns a distance, a genuine/forged decision, and a confidence
score. This is the real-world framing of signature verification -- you
always verify *against a known reference*, not classify a signature in
isolation.
"""
import os
import sys

import torch

sys.path.append(os.path.dirname(__file__))
from dataset import preprocess
from model import SiameseNet
from PIL import Image


class SignatureVerifier:
    def __init__(self, checkpoint_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        self.model = SiameseNet(embedding_dim=ckpt["embedding_dim"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.threshold = ckpt.get("threshold", 0.5)
        self.val_eer = ckpt.get("val_eer", None)

    def _load(self, path_or_file):
        img = Image.open(path_or_file).convert("RGB")
        return preprocess(img).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def verify(self, reference_path, candidate_path):
        ref = self._load(reference_path)
        cand = self._load(candidate_path)

        emb_ref = self.model.get_embedding(ref)
        emb_cand = self.model.get_embedding(cand)
        distance = torch.nn.functional.pairwise_distance(emb_ref, emb_cand).item()

        is_genuine = distance < self.threshold

        # Map distance to a rough 0-1 confidence for display purposes.
        # This is NOT a calibrated probability -- it's a linear squeeze
        # around the decision threshold so the UI has something intuitive
        # to show. For a real deployment you'd calibrate this (e.g.
        # Platt scaling) on held-out data.
        spread = max(self.threshold, 1e-6)
        raw = (self.threshold - distance) / spread
        confidence = 1 / (1 + pow(2.71828, -3 * raw))  # sigmoid squeeze

        return {
            "distance": distance,
            "threshold": self.threshold,
            "is_genuine": bool(is_genuine),
            "confidence": float(confidence),
            "label": "Genuine" if is_genuine else "Forged / Mismatch",
        }
