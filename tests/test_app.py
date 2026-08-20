import io
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


def get_client():
    from app import app
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_loads():
    client = get_client()
    r = client.get("/")
    assert r.status_code == 200
    assert b"Signature Verification" in r.data


def test_verify_missing_files_redirects_with_flash():
    client = get_client()
    r = client.post("/verify", data={}, content_type="multipart/form-data", follow_redirects=True)
    assert r.status_code == 200
    assert b"upload both" in r.data.lower()


def test_verify_rejects_non_image_extension():
    client = get_client()
    data = {
        "reference": (io.BytesIO(b"not an image"), "ref.txt"),
        "candidate": (io.BytesIO(b"not an image"), "cand.txt"),
    }
    r = client.post("/verify", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert r.status_code == 200
    assert b"only png/jpg" in r.data.lower()
