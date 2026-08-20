"""
Flask app for signature verification.

Unlike the original project (upload one signature -> genuine/forged),
this compares a CANDIDATE signature against a REFERENCE signature the
user trusts (e.g. one on file for that customer/employee). That's how
real signature verification works: a lone signature image, with no
reference to compare against, doesn't carry enough information to judge
authenticity.
"""
import os
import sys
import uuid

from flask import Flask, render_template, request, flash, redirect, url_for

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from infer import SignatureVerifier

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, "static", "uploads")
CHECKPOINT_PATH = os.path.join(APP_ROOT, "checkpoints", "best_model.pt")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB per upload

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-me")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

verifier = None
if os.path.exists(CHECKPOINT_PATH):
    verifier = SignatureVerifier(CHECKPOINT_PATH)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_upload(file_storage):
    ext = file_storage.filename.rsplit(".", 1)[1].lower()
    safe_name = f"{uuid.uuid4().hex}.{ext}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
    file_storage.save(path)
    return path


@app.route("/")
def home():
    model_ready = verifier is not None
    return render_template("index.html", model_ready=model_ready)


@app.route("/verify", methods=["POST"])
def verify():
    if verifier is None:
        flash("Model checkpoint not found. Train the model first (see README).")
        return redirect(url_for("home"))

    ref_file = request.files.get("reference")
    cand_file = request.files.get("candidate")

    if not ref_file or not cand_file or ref_file.filename == "" or cand_file.filename == "":
        flash("Please upload both a reference signature and a candidate signature.")
        return redirect(url_for("home"))

    if not (allowed_file(ref_file.filename) and allowed_file(cand_file.filename)):
        flash("Only PNG/JPG images are supported.")
        return redirect(url_for("home"))

    try:
        ref_path = save_upload(ref_file)
        cand_path = save_upload(cand_file)
        result = verifier.verify(ref_path, cand_path)
    except Exception as e:
        flash(f"Could not process the images: {e}")
        return redirect(url_for("home"))

    return render_template(
        "result.html",
        reference_path=os.path.relpath(ref_path, APP_ROOT),
        candidate_path=os.path.relpath(cand_path, APP_ROOT),
        result=result,
    )


@app.errorhandler(413)
def too_large(e):
    flash("File too large (max 8MB per image).")
    return redirect(url_for("home"))


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
