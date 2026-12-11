"""Model loading, image preprocessing, and score-level fusion utilities."""
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

IMG_SIZE = (224, 224)


def load_model(path):
    """Load a trained Keras model with compatibility-safe inference settings.

    compile=False avoids deserializing training-only optimizer/loss objects.
    A legacy BatchNormalization config may still be incompatible with the
    installed Keras version; that must be handled by using the matching
    TensorFlow/Keras version used to create the H5 file, not by dropping
    serialized layer parameters or rebuilding weights.
    """
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {model_path.resolve()}. "
            "Check that the model exists and Git LFS has downloaded the real model file."
        )
    # Git LFS pointer files are tiny text files, not loadable models.
    with model_path.open("rb") as handle:
        header = handle.read(200)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(
            f"{model_path} is a Git LFS pointer, not the model weights. "
            "Run 'git lfs pull' in the repository directory."
        )
    try:
        return tf.keras.models.load_model(str(model_path), compile=False)
    except TypeError as exc:
        message = str(exc)
        if "renorm" in message or "BatchNormalization" in message:
            raise RuntimeError(
                "This H5 model was saved with a Keras BatchNormalization "
                "configuration that the installed Keras cannot deserialize. "
                "Use the TensorFlow/Keras version used during training "
                "(the legacy config is commonly compatible with TensorFlow 2.15.1 / Keras 2.15), "
                "then load with compile=False. Do not retrain or edit model weights."
            ) from exc
        raise


def preprocess(img_path):
    """Load an image and scale pixel values to [0, 1]."""
    img = image.load_img(img_path, target_size=IMG_SIZE, color_mode="rgb")
    img_array = image.img_to_array(img).astype("float32") / 255.0
    return np.expand_dims(img_array, axis=0)


def predict_single(model, img_array, model_type):
    """Return abnormality probability for the selected modality."""
    prediction = np.asarray(model.predict(img_array, verbose=0))
    if prediction.size != 1:
        raise ValueError(
            f"Expected a single sigmoid output, received output shape {prediction.shape}. "
            "Check the model architecture and class mapping."
        )
    prob = float(prediction.reshape(-1)[0])
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"Model returned a probability outside [0, 1]: {prob}")

    modality = model_type.lower()
    if modality == "xray":
        # Training mapping: NORMAL=0, PNEUMONIA=1.
        return prob
    if modality == "ct":
        # Training mapping: ABNORMAL=0, NORMAL=1.
        return 1.0 - prob
    raise ValueError("model_type must be 'xray' or 'ct'")


def fuse_predictions(xray_prob=None, ct_prob=None):
    """Average available modality abnormality scores."""
    scores = [p for p in (xray_prob, ct_prob) if p is not None]
    if not scores:
        return "No Prediction", 0.0
    if any(not 0.0 <= float(p) <= 1.0 for p in scores):
        raise ValueError("All modality probabilities must be between 0 and 1.")
    score = float(sum(scores) / len(scores))
    return ("Abnormal" if score >= 0.5 else "Normal"), score
