"""
Siamese convolutional network for offline signature verification.

Architecture is a compact version of the embedding CNNs used in
SigNet-style signature verification work: a shared-weight CNN encodes
each of the two input signatures into an embedding vector, and we train
so that genuine pairs (same writer, both real) end up close together in
embedding space while genuine/forgery pairs end up far apart.

At inference time there's no fixed "genuine/forged" classifier head --
you compute the Euclidean distance between the two embeddings and
compare it to a decision threshold (picked from validation data, see
evaluate.py). This is what makes it "writer-independent": the network
never needs to have seen the person's signature during training, it only
needs to know what "same signature" vs "different signature" looks like
in general.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 155x220 -> 77x110

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 38x55

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # -> 19x27

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),  # -> 128 x 6 x 6, fixed size regardless of input
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)  # unit-norm embedding -> distances stay well-scaled
        return x


class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.embedding_net = EmbeddingNet(embedding_dim)

    def forward(self, x_a, x_b):
        emb_a = self.embedding_net(x_a)
        emb_b = self.embedding_net(x_b)
        return emb_a, emb_b

    def get_embedding(self, x):
        return self.embedding_net(x)


class ContrastiveLoss(nn.Module):
    """
    label = 1 -> genuine pair (should be close): loss pulls distance to 0
    label = 0 -> impostor pair (should be far): loss pushes distance past margin
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb_a, emb_b, label):
        dist = F.pairwise_distance(emb_a, emb_b)
        loss_genuine = label * dist.pow(2)
        loss_impostor = (1 - label) * F.relu(self.margin - dist).pow(2)
        return (loss_genuine + loss_impostor).mean()
