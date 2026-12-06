# Plant Disease Helper

Leafline is a local-first Flask app for exploring possible plant disease matches from a leaf image. It pairs a CNN image classifier with an editable plant-care library and a Grad-CAM visualization that shows image regions that influenced the model.

## What is implemented

- **Image classification:** MobileNetV2 transfer learning supports 19 starter labels across tomato, potato, bell pepper, and corn. Training uses augmentation, a held-out validation split, early stopping, and optional ImageNet weights.
- **Dataset preparation:** `training/prepare_dataset.py` validates image files, checks exact duplicates, maps folder names to the included taxonomy, and produces reproducible training and validation CSVs.
- **Confidence and visual explanation:** Results show the top three model matches and a Grad-CAM overlay. Scores are normalized among the selected plant's classes and are not calibrated probabilities.
- **Plant care library:** `data/care_guides.json` provides identifying clues, treatment ideas, prevention steps, and general care for each starter label. These entries are editable and emphasize local confirmation for serious or fast-spreading problems.
- **Guided upload:** The web form accepts a photo, plant type, and optional symptom note. The note is shown as context but does not alter the CNN prediction.

## Run locally

Requires Python 3.10 or newer. TensorFlow support depends on your operating system and hardware; use a compatible Python/TensorFlow combination for your machine.

```powershell
cd plant-disease-helper
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` and keep the terminal open. The base requirements start the web app without TensorFlow; until a trained model exists, the app shows a setup message instead of returning a made-up diagnosis. Do not use VS Code Live Server for this Flask project.

## Prepare a labeled image collection

The project includes the label taxonomy and preparation code, but **does not include image files or a trained model**. Add authorized, correctly labeled images under `dataset/images/`, one directory per exact `class_id` from `data/classes.json`:

```text
dataset/images/
  Tomato___Early_blight/
    tomato_001.jpg
  Tomato___healthy/
    tomato_002.jpg
  Potato___Late_blight/
    potato_001.jpg
```

There are 19 labels: 10 tomato labels, 3 potato labels, 2 bell pepper labels, and 4 corn labels, each including a healthy class. The same crop can have overlapping symptoms, so review labels before training. Keep source name, source URL, license/permission, collection date, original label, mapped label, and plant/source-group identifier for each imported image in your dataset records. Do not use images unless their terms allow your intended use. Prefer field images from varied locations, cultivars, lighting, and growth stages; a model trained only on clean laboratory-style images may not work well on garden photos. Keep images from the same plant or capture session in the same split to reduce validation leakage.

Prepare splits and train:

```powershell
python -m pip install -r requirements-ml.txt
python training/prepare_dataset.py --validation-fraction 0.2 --seed 42
python training/train_model.py --epochs 16 --weights imagenet
```

The first training run with `--weights imagenet` may download pretrained weights. Use `--weights none` to train from random initialization when offline, with the expectation that substantially more labeled data and training will be needed. The training script only trains categories represented in your training split; collect and review examples for every label you expect the model to recognize. Prepared CSVs, source images, model weights, and uploaded photos are excluded from source control.

After training, the app loads `models/plant_disease.keras` and `models/class_names.json` automatically. Retrain whenever the label set changes.

## Extend the taxonomy and care guides

1. Add a `class_id`, plant name, display condition, and healthy flag to `data/classes.json`.
2. Add a matching care guide in `data/care_guides.json` with `clues`, `treatment`, `prevention`, and `care` fields.
3. Add labeled images in the matching `dataset/images/<class_id>/` folder and retrain.

Keep treatment notes conservative and adapt them to local regulations and growing conditions. This tool is educational support, not a confirmed diagnosis or a substitute for local agricultural or horticultural advice.

## Configuration and privacy

- Set `FLASK_SECRET_KEY` to a random value before exposing the app beyond your own computer.
- Set `FLASK_DEBUG=1` only for local development.
- Uploads are stored in `static/uploads/` so the result and heatmap can be displayed. The app has no account or cloud upload feature. Clear this folder when you want to remove stored photos.
- The development server is not intended for public deployment. Add production serving, authentication, upload retention controls, and security review before hosting it for other users.

## Project layout

```text
app.py                         Flask routes and upload flow
ml/predictor.py                CNN inference and Grad-CAM
training/prepare_dataset.py    Dataset validation and split manifest
training/train_model.py        MobileNetV2 training pipeline
data/classes.json              Starter multi-crop label taxonomy
data/care_guides.json          Editable diagnosis and care library
templates/                     Upload, result, and model-setup pages
static/                        Styles, upload preview, local images
```
