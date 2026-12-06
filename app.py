from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from ml.predictor import ModelNotReady, PlantDiseasePredictor

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "static" / "uploads"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("FLASK_SECRET_KEY", "local-dev-key-change-me"), MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
predictor = PlantDiseasePredictor(ROOT / "models")
CLASSES = json.loads((ROOT / "data" / "classes.json").read_text(encoding="utf-8"))
CARE = json.loads((ROOT / "data" / "care_guides.json").read_text(encoding="utf-8"))
CLASS_INFO = {item["class_id"]: item for item in CLASSES}
PLANTS = sorted({item["plant"] for item in CLASSES})


@app.errorhandler(413)
def too_large(_error):
    flash("That image is too large. Choose a file under 8 MB.", "error")
    return redirect(url_for("index"))


@app.get("/")
def index():
    return render_template("index.html", plants=PLANTS, model_ready=predictor.ready)


@app.post("/analyze")
def analyze():
    upload = request.files.get("photo")
    plant = request.form.get("plant", "Any plant")
    if not upload or not upload.filename:
        flash("Choose a plant photo to continue.", "error")
        return redirect(url_for("index"))
    if plant not in PLANTS and plant != "Any plant":
        flash("Choose one of the listed plant types.", "error")
        return redirect(url_for("index"))
    extension = Path(secure_filename(upload.filename)).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        flash("Use a JPG, PNG, or WebP image.", "error")
        return redirect(url_for("index"))

    file_id = uuid.uuid4().hex
    image_path = UPLOAD_DIR / f"{file_id}.jpg"
    explanation_path = UPLOAD_DIR / f"{file_id}-explanation.jpg"
    try:
        with Image.open(upload.stream) as image:
            image.verify()
        upload.stream.seek(0)
        with Image.open(upload.stream) as image:
            image.convert("RGB").save(image_path, format="JPEG", quality=92)
    except (UnidentifiedImageError, OSError, ValueError):
        flash("We could not read that image. Try a clear JPG, PNG, or WebP photo.", "error")
        return redirect(url_for("index"))

    try:
        predictions = predictor.predict(image_path, plant_filter=plant, top_k=3)
        for result in predictions:
            result.update(CLASS_INFO.get(result["class_id"], {}))
            result["care_guide"] = CARE.get(result["class_id"], {})
        predictor.explain(image_path, predictions[0]["class_id"], explanation_path)
    except ModelNotReady as exc:
        return render_template("not_ready.html", message=str(exc), photo=url_for("static", filename=f"uploads/{image_path.name}")), 503
    except Exception as exc:
        app.logger.exception("Image analysis failed")
        flash("Analysis could not be completed. Check the model setup and try again.", "error")
        image_path.unlink(missing_ok=True)
        return redirect(url_for("index"))

    return render_template(
        "result.html",
        predictions=predictions,
        photo=url_for("static", filename=f"uploads/{image_path.name}"),
        explanation=url_for("static", filename=f"uploads/{explanation_path.name}"),
        selected_plant=plant,
        symptoms=request.form.get("symptoms", "").strip()[:240],
    )


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
