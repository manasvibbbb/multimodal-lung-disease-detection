"""Grad-CAM utilities for ResNet50 image classifiers."""
import cv2
import numpy as np
import tensorflow as tf


def get_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block3_out"):
    """Generate a normalized Grad-CAM heatmap for a single image."""
    try:
        target_layer = model.get_layer(last_conv_layer_name)
    except ValueError as exc:
        available = [layer.name for layer in model.layers if "conv" in layer.name.lower()]
        raise ValueError(
            f"Grad-CAM layer '{last_conv_layer_name}' was not found. "
            f"Convolutional layers include: {available[-10:]}"
        ) from exc

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    image_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor, training=False)
        # This project uses a single sigmoid output for binary classification.
        score = predictions[:, 0]

    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        raise RuntimeError(
            "Could not calculate Grad-CAM gradients for this model output."
        )

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    feature_maps = conv_outputs[0]
    heatmap = tf.reduce_sum(feature_maps * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)

    maximum = tf.reduce_max(heatmap)
    heatmap = tf.math.divide_no_nan(heatmap, maximum)
    return heatmap.numpy()


def overlay_heatmap(img_path, heatmap):
    """Blend a Grad-CAM heatmap over the original image."""
    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Could not read uploaded image: {img_path}")

    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2:
        raise ValueError(f"Expected a 2D Grad-CAM heatmap, got shape {heatmap.shape}")

    resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    colored = cv2.applyColorMap(
        np.uint8(np.clip(resized, 0.0, 1.0) * 255),
        cv2.COLORMAP_JET,
    )
    return cv2.addWeighted(image, 0.6, colored, 0.4, 0)
