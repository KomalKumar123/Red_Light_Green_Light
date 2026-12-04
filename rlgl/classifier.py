"""Live movement-class predictions from the trained Random Forest."""
import json
from pathlib import Path

import numpy as np

from .features import FeatureBuilder


class LiveClassifier:
    def __init__(self, model_path, smooth=0.6):
        import joblib

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run train_model.py first")
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.columns = bundle["columns"]
        self.classes = [str(c) for c in self.model.classes_]
        self.smooth = smooth
        self.builders = {}
        self.proba = {}
        meta = path.with_suffix(".json")
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}

    def update(self, key, person, frame_shape, t, pixel_motion=0.0):
        """Returns 'label 87%' for a tracked person."""
        h, w = frame_shape[:2]
        fb = self.builders.setdefault(key, FeatureBuilder())
        f = fb.update(person.kpts, person.conf, person.box, w, h, t, pixel_motion)
        x = np.array([[f[c] for c in self.columns]], np.float32)
        p = self.model.predict_proba(x)[0]
        prev = self.proba.get(key)
        p = p if prev is None else self.smooth * prev + (1 - self.smooth) * p
        self.proba[key] = p
        j = int(np.argmax(p))
        return f"{self.classes[j]} {p[j] * 100:.0f}%"

    def forget(self, key):
        self.builders.pop(key, None)
        self.proba.pop(key, None)
