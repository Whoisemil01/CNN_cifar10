import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import keras
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = keras.models.load_model(os.path.join(BASE, "model.keras"))
CLASSES = json.load(open(os.path.join(BASE, "labels.json")))


def predict_image(img):
    # img: path to an image file, or array with shape (32, 32, 3)
    if isinstance(img, str):
        img = Image.open(img).convert("RGB").resize((32, 32))
    img = np.array(img, dtype="float32")
    if img.max() > 1.0:
        img = img / 255.0   # same scaling as training
    probs = MODEL.predict(img[np.newaxis], verbose=0)[0]
    return CLASSES[int(probs.argmax())]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, ":", predict_image(path))
