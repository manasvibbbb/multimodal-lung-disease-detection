"""Optional Gemini-generated explanation with a safe local fallback.

Set GEMINI_API_KEY in the environment. Never commit API keys to source control.
"""
import os


def explain(prediction, score):
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = f"""
This is an experimental AI image-analysis output, not a diagnosis.
Prediction label: {prediction}
Combined abnormality score: {score:.2f}

Explain in plain language what the model score means, state that it does not
confirm or exclude disease, and recommend review by a qualified clinician.
Do not infer a specific disease from this score.
"""
            response = client.models.generate_content(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                contents=prompt,
            )
            if response and response.text:
                return response.text
        except Exception:
            pass

    return (
        f"The model classified this upload as {prediction} with an abnormality "
        f"score of {score:.2f}. This score is an output of the research model, "
        "not a medical diagnosis. It cannot confirm or rule out pneumonia or "
        "another condition. Please ask a qualified clinician or radiologist "
        "to interpret the images alongside symptoms and clinical history."
    )
