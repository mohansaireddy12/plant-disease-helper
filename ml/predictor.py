"""Model loading, prediction and Grad-CAM explanation helpers."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


class ModelNotReady(RuntimeError):
    pass


class PlantDiseasePredictor:
    def __init__(self, model_dir: Path, image_size: int = 224):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "plant_disease.keras"
        self.labels_path = self.model_dir / "class_names.json"
        self.image_size = image_size
        self._model = None
        self._labels = None
        self._tf = None

    @property
    def ready(self):
        return self.model_path.exists() and self.labels_path.exists()

    def _load(self):
        if not self.ready:
            raise ModelNotReady("The CNN model has not been trained yet. Follow the training steps in README.md.")
        if self._model is None:
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise ModelNotReady("TensorFlow is missing. Install the packages in requirements.txt.") from exc
            self._tf = tf
            self._model = tf.keras.models.load_model(self.model_path)
            self._labels = json.loads(self.labels_path.read_text(encoding="utf-8"))

    def _image_tensor(self, image_path: Path):
        image = Image.open(image_path).convert("RGB").resize((self.image_size, self.image_size))
        # MobileNetV2 preprocessing maps byte-scale RGB pixels to [-1, 1].
        arr = np.asarray(image, dtype=np.float32)
        arr = self._tf.keras.applications.mobilenet_v2.preprocess_input(arr)
        return self._tf.convert_to_tensor(arr[None, ...])

    def predict(self, image_path: Path, plant_filter: str | None = None, top_k: int = 3):
        self._load()
        tensor = self._image_tensor(image_path)
        probs = self._model(tensor, training=False).numpy()[0]
        classes = self._labels
        indices = list(range(len(classes)))
        if plant_filter and plant_filter != "Any plant":
            prefixes = {"Tomato": "Tomato___", "Potato": "Potato___", "Bell pepper": "Pepper__bell___", "Corn": "Corn_(maize)___"}
            prefix = prefixes.get(plant_filter)
            indices = [i for i, class_id in enumerate(classes) if prefix and class_id.startswith(prefix)]
        normalizer = float(np.sum(probs[indices])) if indices else 0.0
        indices.sort(key=lambda i: float(probs[i]), reverse=True)
        selected = indices[:top_k]
        return [{"class_id": classes[i], "confidence": float(probs[i] / normalizer) if normalizer else float(probs[i])} for i in selected]

    def explain(self, image_path: Path, class_id: str, output_path: Path):
        """Write a Grad-CAM overlay using MobileNetV2's final spatial feature map."""
        self._load()
        tf = self._tf
        try:
            class_index = self._labels.index(class_id)
            backbone = self._model.get_layer("mobilenetv2_backbone")
        except ValueError as exc:
            raise RuntimeError("Could not find the requested class or CNN feature layer.") from exc
        grad_model = tf.keras.Model(self._model.inputs, [backbone.output, self._model.output])
        tensor = self._image_tensor(image_path)
        with tf.GradientTape() as tape:
            features, predictions = grad_model(tensor, training=False)
            score = predictions[:, class_index]
        gradients = tape.gradient(score, features)
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heatmap = tf.reduce_sum(weights * features, axis=-1)[0]
        heatmap = tf.maximum(heatmap, 0)
        maximum = tf.reduce_max(heatmap)
        heatmap = tf.where(maximum > 0, heatmap / maximum, heatmap).numpy()
        heat = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize((224, 224))
        # A simple red/yellow map keeps dependencies small and the highlighted region legible.
        h = np.asarray(heat, dtype=np.float32) / 255.0
        color = np.zeros((*h.shape, 3), dtype=np.uint8)
        color[..., 0] = np.uint8(np.clip(h * 2.0, 0, 1) * 255)
        color[..., 1] = np.uint8(np.clip((h - 0.35) * 1.55, 0, 1) * 255)
        base = Image.open(image_path).convert("RGB").resize((224, 224))
        overlay = Image.blend(base, Image.fromarray(color), alpha=0.42)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(output_path, format="JPEG", quality=88)
        return output_path
