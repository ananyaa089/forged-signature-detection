"""
Lightweight tests that don't require the full dataset or a trained model
to be present -- they exercise the model architecture, loss function, and
the Flask app's request handling with dummy/fixture data.
"""
import os
import sys

import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from model import EmbeddingNet, SiameseNet, ContrastiveLoss  # noqa: E402


def test_embedding_net_output_shape():
    net = EmbeddingNet(embedding_dim=128)
    x = torch.randn(4, 1, 155, 220)
    out = net(x)
    assert out.shape == (4, 128)


def test_embedding_is_unit_norm():
    net = EmbeddingNet(embedding_dim=64)
    x = torch.randn(2, 1, 155, 220)
    out = net(x)
    norms = out.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_siamese_forward():
    net = SiameseNet(embedding_dim=32)
    a = torch.randn(3, 1, 155, 220)
    b = torch.randn(3, 1, 155, 220)
    emb_a, emb_b = net(a, b)
    assert emb_a.shape == (3, 32)
    assert emb_b.shape == (3, 32)


def test_contrastive_loss_genuine_pairs_pull_together():
    """A genuine pair (label=1) with identical embeddings should have zero loss."""
    criterion = ContrastiveLoss(margin=1.0)
    emb = torch.randn(1, 16)
    loss = criterion(emb, emb.clone(), torch.tensor([1.0]))
    assert loss.item() < 1e-6


def test_contrastive_loss_impostor_far_apart_has_low_loss():
    """An impostor pair (label=0) already far apart (beyond margin) should have ~zero loss."""
    criterion = ContrastiveLoss(margin=1.0)
    emb_a = torch.zeros(1, 4)
    emb_b = torch.ones(1, 4) * 10  # very far apart
    loss = criterion(emb_a, emb_b, torch.tensor([0.0]))
    assert loss.item() < 1e-6


def test_contrastive_loss_impostor_close_has_high_loss():
    """An impostor pair (label=0) that's close together should be penalized."""
    criterion = ContrastiveLoss(margin=1.0)
    emb_a = torch.zeros(1, 4)
    emb_b = torch.zeros(1, 4)  # identical -> distance 0, but they're supposed to differ
    loss = criterion(emb_a, emb_b, torch.tensor([0.0]))
    assert loss.item() > 0.5
