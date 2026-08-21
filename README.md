# Signature Verification with a Writer-Independent Siamese Network

**[Live Demo](https://forged-signature-detection.onrender.com/)**

> ⏱️ **Note on the live demo:** this is hosted on Render's free tier, which spins the app down after ~15 minutes of inactivity to save resources. If you're the first visitor in a while, the first load can take **30–60 seconds** while the container restarts and the model loads back into memory. Once it's warm, verification is near-instant. This is a hosting limitation, not a reflection of the model's actual inference speed — if you'd like to see it running warm, give it a minute and refresh.

A signature forgery detection project using **Siamese CNN** trained on the
[CEDAR signature dataset](https://cedar.buffalo.edu/NIJ/data/signatures.rar)
(55 writers, 24 genuine + 24 forged signatures each), evaluated the way
signature verification is evaluated in practice.

## Why this approach

Most beginner signature-forgery projects train a classifier to label a single
signature image as "genuine" or "forged," using a random train/test split.
Two problems with that:

1. **It's not how verification actually works.** In the real world you don't
   judge a signature in isolation - you compare it against a *reference*
   signature you trust (e.g. one on file for that customer). This project
   verifies pairs, not single images.
2. **A random split leaks writer identity.** If the same person's signatures
   appear in both train and test, a model can partly learn "this person's
   ink density is ~0.07" instead of learning what forgery looks like in
   general, inflating accuracy in a way that won't hold up on a new signer.

Here, the 55 CEDAR writers are split at the *writer* level (train/val/test),
so evaluation reflects performance on people the model has never encountered
- the standard "writer-independent" protocol used in real signature
verification research (e.g. SigNet, Dey et al. 2017).

## How it works

1. **Pair generation** (`data/prepare_pairs.py`) - builds genuine-genuine
   pairs (label 1) and genuine-forgery pairs (label 0) per writer, with
   writers assigned exclusively to train, val, or test.
2. **Siamese CNN** (`src/model.py`) - a shared-weight CNN encodes each
   signature into a 128-d embedding; trained with **contrastive loss** so
   genuine pairs end up close together in embedding space and forged pairs
   end up far apart.
3. **Verification** (`src/infer.py`) - at inference time there's no
   classifier head. You embed both images and threshold the distance
   between them. The threshold is picked from the **Equal Error Rate (EER)**
   on validation data — the standard operating point in biometric/signature
   verification (where the false-accept rate equals the false-reject rate).
4. **Flask app** (`app.py`) - upload a reference and a candidate signature,
   get a genuine/forged decision with a confidence score.

## Results

Metrics from `src/evaluate.py` on the held-out test writers: **EER**, **ROC-AUC**, and accuracy at the deployed threshold.

| Metric | Value |
|---|---|
| EER | 0.0000 |
| ROC-AUC | 1.0000 |
| Accuracy @ deployed threshold | 99.27% |
| Test writers | 10 (fully held out) |
| Test pairs | 5,760 (2,760 genuine / 3,000 impostor) |
| Training pairs used | 20,160 (35 writers, 30 epochs, GPU) |

## Possible extensions

- Data augmentation (small rotations/shears) to improve robustness
- Triplet loss instead of contrastive loss (compare against both a
  genuine and forged reference simultaneously)
- Grad-CAM style visualization of which strokes drove the decision
- A second dataset (e.g. BHSig260) to test cross-dataset generalization
- Calibrated confidence via Platt scaling
