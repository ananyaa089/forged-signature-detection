# Signature Verification with a Writer-Independent Siamese Network

A rebuild of a signature forgery detection project, moving from hand-crafted
global image features + a small MLP to a **Siamese CNN** trained on the
[CEDAR signature dataset](https://cedar.buffalo.edu/NIJ/data/signatures.rar)
(55 writers, 24 genuine + 24 forged signatures each), evaluated the way
signature verification is evaluated in practice: on writers the model has
**never seen during training**.

## Why this approach

Most beginner signature-forgery projects train a classifier to label a single
signature image as "genuine" or "forged," using a random train/test split.
Two problems with that:

1. **It's not how verification actually works.** In the real world you don't
   judge a signature in isolation — you compare it against a *reference*
   signature you trust (e.g. one on file for that customer). This project
   verifies pairs, not single images.
2. **A random split leaks writer identity.** If the same person's signatures
   appear in both train and test, a model can partly learn "this person's
   ink density is ~0.07" instead of learning what forgery looks like in
   general, inflating accuracy in a way that won't hold up on a new signer.

Here, the 55 CEDAR writers are split at the *writer* level (train/val/test),
so evaluation reflects performance on people the model has never encountered
— the standard "writer-independent" protocol used in real signature
verification research (e.g. SigNet, Dey et al. 2017).

## How it works

1. **Pair generation** (`data/prepare_pairs.py`) — builds genuine-genuine
   pairs (label 1) and genuine-forgery pairs (label 0) per writer, with
   writers assigned exclusively to train, val, or test.
2. **Siamese CNN** (`src/model.py`) — a shared-weight CNN encodes each
   signature into a 128-d embedding; trained with **contrastive loss** so
   genuine pairs end up close together in embedding space and forged pairs
   end up far apart.
3. **Verification** (`src/infer.py`) — at inference time there's no
   classifier head. You embed both images and threshold the distance
   between them. The threshold is picked from the **Equal Error Rate (EER)**
   on validation data — the standard operating point in biometric/signature
   verification (where the false-accept rate equals the false-reject rate).
4. **Flask app** (`app.py`) — upload a reference and a candidate signature,
   get a genuine/forged decision with a confidence score.

## Results

Metrics from `src/evaluate.py` on the held-out test writers (never seen in
training): **EER**, **ROC-AUC**, and accuracy at the deployed threshold.

> The checkpoint in this repo is from a quick CPU smoke-test run (small pair
> subset, 3 epochs) — it exists to prove the pipeline is correct end-to-end.
> For real numbers, retrain on the full pair set using `notebooks/train_on_colab.ipynb`
> (free GPU) and swap in that checkpoint. Update this table with your results:

| Metric | Value (smoke test — replace after full training) |
|---|---|
| EER | 0.0075 |
| ROC-AUC | 0.9999 |
| Accuracy @ deployed threshold | 98.1% |
| Test writers | 10 (fully held out) |
| Test pairs | 800 (400 genuine / 400 impostor) |
| Training pairs used | 200 of 2,800 available (3 epochs, CPU) |

Run `src/plot_results.py` to regenerate `reports/roc_curve.png` and
`reports/distance_distribution.png` for these numbers.

## Project structure

```
sigverify/
├── data/
│   └── prepare_pairs.py     # writer-independent pair generation
├── src/
│   ├── dataset.py           # PyTorch Dataset + preprocessing
│   ├── model.py             # Siamese CNN + contrastive loss
│   ├── train.py             # training loop, checkpoints best val EER
│   ├── evaluate.py          # EER / ROC-AUC computation
│   ├── plot_results.py      # ROC curve + distance distribution plots
│   └── infer.py             # SignatureVerifier used by the Flask app
├── app.py                   # Flask verification app
├── templates/, static/      # app frontend
├── tests/                   # pytest unit tests (model, loss, EER math, app routes)
├── notebooks/
│   └── train_on_colab.ipynb # full-scale GPU training notebook
├── Dockerfile
└── requirements.txt
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 1. Get the data

Download the CEDAR signature dataset (`signatures/full_org`, `signatures/full_forg`)
and place it somewhere on disk, e.g. `./cedar_raw/signatures`.

### 2. Build pairs

```bash
python data/prepare_pairs.py \
    --data_dir ./cedar_raw/signatures \
    --out_dir ./data \
    --max_pos_per_writer 276 \
    --max_neg_per_writer 300
```

### 3. Train

Locally (CPU, small-scale smoke test):
```bash
cd src
python train.py --data_dir ../data --out_dir ../checkpoints \
    --epochs 5 --batch_size 16 --limit_train 500 --limit_val 200
```

For a real run, use `notebooks/train_on_colab.ipynb` on a free Colab GPU —
CPU-only training on the full pair set (tens of thousands of pairs) is
impractically slow.

### 4. Evaluate

```bash
python evaluate.py --checkpoint ../checkpoints/best_model.pt --csv ../data/pairs_test.csv
python plot_results.py --checkpoint ../checkpoints/best_model.pt --csv ../data/pairs_test.csv --out_dir ../reports
```

### 5. Run the app

```bash
cd ..
python app.py
```
Visit `http://localhost:5000`.

Or with Docker:
```bash
docker build -t sigverify .
docker run -p 5000:5000 -v $(pwd)/checkpoints:/app/checkpoints sigverify
```

### 6. Run tests

```bash
python -m pytest tests/ -v
```

## Known limitations (worth stating out loud)

- **Skilled vs. random forgeries**: CEDAR forgeries are produced by people
  who practiced the signature — a harder, more realistic task than random
  forgeries, but still not identical to real fraud attempts.
- **Confidence score is not calibrated.** It's a display-friendly squeeze
  around the decision threshold, not a true probability. Calibrating it
  (e.g. Platt scaling / isotonic regression on held-out data) would be a
  good next step.
- **Not a forensic tool.** This is a portfolio/ML-engineering project, not
  a certified system for legal, financial, or identity decisions — the app
  says so on the results page, and it's worth saying in an interview too.
- **Single dataset.** Generalization to signatures in different scripts,
  writing instruments, or scan qualities than CEDAR is untested.

## Possible extensions

- Data augmentation (small rotations/shears) to improve robustness
- Triplet loss instead of contrastive loss (compare against both a
  genuine and forged reference simultaneously)
- Grad-CAM style visualization of which strokes drove the decision
- A second dataset (e.g. BHSig260) to test cross-dataset generalization
- Calibrated confidence via Platt scaling
