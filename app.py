"""Streamlit interface for the multi-modal lung image demonstration."""
from pathlib import Path
import tempfile

import streamlit as st

from src.predict import load_model, preprocess, predict_single, fuse_predictions
from src.gradcam import get_gradcam_heatmap, overlay_heatmap
from src.explain import explain

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Multi-Modal Lung Disease Detection",
    page_icon="🫁",
    layout="wide",
)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("System Information")
    st.write("### AI Models")
    st.write("• ResNet50 - X-Ray")
    st.write("• ResNet50 - CT Scan")
    st.write("### Technologies")
    st.write("• Transfer Learning")
    st.write("• Grad-CAM")
    st.write("• Gemini AI")
    st.write("### Supported Inputs")
    st.write("• Chest X-Ray")
    st.write("• Chest CT Scan")
    st.write("---")
    st.subheader("Recent Analyses")
    for item in st.session_state.history[-5:]:
        st.write(f"• {item['Prediction']} ({item['Confidence']})")

st.title("🫁 Multi-Modal Lung Disease Detection")
st.info(
    "AI-powered research demonstration using chest X-ray, CT scan, "
    "ResNet50 and Grad-CAM. This is not a clinical diagnostic tool."
)
st.write("Upload a chest X-ray and/or CT scan image for an experimental analysis.")

xray_file = st.file_uploader("Upload Chest X-ray", type=["jpg", "jpeg", "png"], key="xray")
ct_file = st.file_uploader("Upload Chest CT Scan", type=["jpg", "jpeg", "png"], key="ct")

if not xray_file and not ct_file:
    st.caption("Upload at least one image. Models are loaded only when analysis is requested.")

if st.button("🔍 Analyze Images", type="primary"):
    if not xray_file and not ct_file:
        st.warning("Please upload at least one image.")
        st.stop()

    try:
        with st.spinner("Loading selected model(s) and analyzing image(s)..."):
            xray_model = None
            ct_model = None
            xray_prob = None
            ct_prob = None
            xray_path = None
            ct_path = None
            xray_img = None
            ct_img = None

            # Temporary files are closed before Keras/PIL/OpenCV reads them (Windows-safe).
            if xray_file is not None:
                with tempfile.NamedTemporaryFile(suffix=Path(xray_file.name).suffix, delete=False) as tmp:
                    tmp.write(xray_file.getvalue())
                    xray_path = tmp.name
                xray_model = load_model(MODEL_DIR / "xray_model.h5")
                xray_img = preprocess(xray_path)
                xray_prob = predict_single(xray_model, xray_img, "xray")

            if ct_file is not None:
                with tempfile.NamedTemporaryFile(suffix=Path(ct_file.name).suffix, delete=False) as tmp:
                    tmp.write(ct_file.getvalue())
                    ct_path = tmp.name
                ct_model = load_model(MODEL_DIR / "ct_model.h5")
                ct_img = preprocess(ct_path)
                ct_prob = predict_single(ct_model, ct_img, "ct")

            label, score = fuse_predictions(xray_prob, ct_prob)

        st.session_state.history.append({
            "Prediction": label,
            "Confidence": f"{score * 100:.1f}%",
        })
        st.subheader("Analysis Results")
        col1, col2, col3 = st.columns(3)
        col1.metric("Prediction", label)
        col2.metric("Abnormality score", f"{score * 100:.1f}%")
        risk = "High" if score >= 0.8 else "Moderate" if score >= 0.5 else "Lower"
        col3.metric("Score band", risk)

        st.warning(
            "Research output only: an abnormality score is not a diagnosis, "
            "and a low score does not rule out disease. Seek clinician/radiologist review."
        )

        st.subheader("Individual Model Scores")
        if xray_prob is not None:
            st.write(f"Chest X-ray abnormality score: {xray_prob:.3f}")
        if ct_prob is not None:
            st.write(f"CT scan abnormality score: {ct_prob:.3f}")

        if xray_prob is not None:
            st.subheader("Chest X-Ray Analysis")
            st.image(xray_file.getvalue(), caption="Original X-Ray", use_container_width=True)
            try:
                heatmap = get_gradcam_heatmap(xray_img, xray_model)
                result = overlay_heatmap(xray_path, heatmap)
                st.image(result, caption="Grad-CAM heatmap", use_container_width=True)
            except Exception as gradcam_error:
                st.warning(f"Grad-CAM could not be generated for the X-ray: {gradcam_error}")

        if ct_prob is not None:
            st.subheader("CT Scan Analysis")
            st.image(ct_file.getvalue(), caption="Original CT Scan", use_container_width=True)
            try:
                heatmap = get_gradcam_heatmap(ct_img, ct_model)
                result = overlay_heatmap(ct_path, heatmap)
                st.image(result, caption="Grad-CAM heatmap", use_container_width=True)
            except Exception as gradcam_error:
                st.warning(f"Grad-CAM could not be generated for the CT scan: {gradcam_error}")

        st.subheader("AI Medical Explanation")
        explanation = explain(label, score)
        st.write(explanation)

        report = f"""MULTI-MODAL LUNG IMAGE ANALYSIS REPORT

Prediction: {label}
Combined abnormality score: {score:.4f}
X-ray abnormality score: {xray_prob if xray_prob is not None else 'Not provided'}
CT abnormality score: {ct_prob if ct_prob is not None else 'Not provided'}

AI explanation:
{explanation}

IMPORTANT: Research demonstration only, not a medical diagnosis.
Please consult a qualified clinician/radiologist.
"""
        st.download_button(
            "📄 Download Analysis Report",
            data=report,
            file_name="lung_image_analysis_report.txt",
            mime="text/plain",
        )

    except Exception as exc:
        st.error("The analysis could not be completed.")
        st.exception(exc)
    finally:
        for path in (locals().get("xray_path"), locals().get("ct_path")):
            if path:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass
