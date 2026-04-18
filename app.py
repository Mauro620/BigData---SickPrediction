import os
import numpy as np
import matplotlib.pyplot as plt
import gradio as gr
import tensorflow as tf
from PIL import Image
from twilio.rest import Client

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
TWILIO_AUTH_TOKEN  = os.getenv("TWILIO_AUTH_TOKEN",  "your_auth_token_here")
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER", "+1XXXXXXXXXX")

MODEL_PATH  = "modelo_cancer.h5"
IMG_SIZE    = (150, 150)
NUM_CLASSES = 5

CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]

CLASS_LABELS = {
    "colon_aca": "Adenocarcinoma de Colon",
    "colon_n":   "Tejido de Colon Benigno",
    "lung_aca":  "Adenocarcinoma de Pulmón",
    "lung_n":    "Tejido de Pulmón Benigno",
    "lung_scc":  "Carcinoma Escamoso de Pulmón",
}

MALIGNANT = {"colon_aca", "lung_aca", "lung_scc"}


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Modelo no encontrado en '{MODEL_PATH}'. "
            "Ejecuta primero: docker compose --profile train run --rm trainer"
        )
    return tf.keras.models.load_model(MODEL_PATH)


MODEL = load_model()


def preprocess_image(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize(IMG_SIZE)
    return np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)


def send_sms(to_number: str, diagnosis: str, confidence: float, is_malignant: bool) -> str:
    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        status = "MALIGNO ⚠️" if is_malignant else "BENIGNO ✅"
        msg = client.messages.create(
            body=(
                f"🔬 DIAGNÓSTICO HISTOPATOLÓGICO\n"
                f"Resultado: {diagnosis}\n"
                f"Estado: {status}\n"
                f"Confianza: {confidence:.1f}%\n"
                f"Sistema BigData IUE"
            ),
            from_=TWILIO_FROM_NUMBER,
            to=to_number,
        )
        return f"SMS enviado (SID: {msg.sid})"
    except Exception as e:
        return f"Error al enviar SMS: {e}"


def predict(image: Image.Image, phone_number: str):
    if image is None:
        return "Por favor, sube una imagen.", None, ""

    predictions  = MODEL.predict(preprocess_image(image), verbose=0)[0]
    pred_idx     = int(np.argmax(predictions))
    pred_class   = CLASS_NAMES[pred_idx]
    pred_label   = CLASS_LABELS[pred_class]
    confidence   = float(predictions[pred_idx]) * 100
    is_malignant = pred_class in MALIGNANT

    result_text = (
        f"**Diagnóstico:** {pred_label}\n\n"
        f"**Estado:** {'⚠️ MALIGNO' if is_malignant else '✅ BENIGNO'}\n\n"
        f"**Confianza:** {confidence:.2f}%\n\n---\n**Probabilidades por clase:**\n"
    )
    for cls, prob in zip(CLASS_NAMES, predictions):
        result_text += f"- {CLASS_LABELS[cls]}: {prob*100:.1f}% {'█' * int(prob * 20)}\n"

    colors = ["#e74c3c" if c in MALIGNANT else "#2ecc71" for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh([CLASS_LABELS[c] for c in CLASS_NAMES], [float(p) * 100 for p in predictions], color=colors)
    ax.set_xlabel("Probabilidad (%)"); ax.set_xlim(0, 100)
    ax.set_title("Distribución de probabilidades por clase")
    for bar, prob in zip(bars, predictions):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{prob*100:.1f}%", va="center", fontsize=9)
    plt.tight_layout()

    sms_status = ""
    if phone_number and phone_number.strip():
        sms_status = send_sms(phone_number.strip(), pred_label, confidence, is_malignant)
    else:
        sms_status = "Número no ingresado. SMS no enviado."

    return result_text, fig, sms_status


def build_interface():
    with gr.Blocks(title="Detección de Cáncer Histopatológico", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🔬 Detección de Cáncer de Pulmón y Colon\n"
            "### Diagnóstico mediante CNN sobre imágenes histopatológicas\n"
            "Sube una imagen para clasificarla entre **5 tipos de tejido** (3 malignos, 2 benignos)."
        )
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Imagen Histopatológica")
                phone_input = gr.Textbox(label="Teléfono para SMS (opcional)", placeholder="+57300XXXXXXX")
                submit_btn  = gr.Button("🔍 Analizar", variant="primary")
            with gr.Column():
                result_output = gr.Markdown(label="Resultado")
                sms_output    = gr.Textbox(label="Estado SMS", interactive=False)

        chart_output = gr.Plot(label="Probabilidades por clase")

        gr.Markdown(
            "---\n"
            "🟢 Benigno: Tejido de Colon / Tejido de Pulmón  \n"
            "🔴 Maligno: Adenocarcinoma de Colon / Adenocarcinoma de Pulmón / Carcinoma Escamoso  \n\n"
            "> ⚠️ Solo para fines académicos. No reemplaza diagnóstico médico profesional."
        )
        submit_btn.click(fn=predict, inputs=[image_input, phone_input], outputs=[result_output, chart_output, sms_output])
    return demo


if __name__ == "__main__":
    build_interface().launch(server_name="0.0.0.0", server_port=7860, show_error=True)
