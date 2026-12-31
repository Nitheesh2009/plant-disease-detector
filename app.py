import json

import numpy as np
import streamlit as st
import tensorflow as tf
import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

LEAF_LABELS = [
    "a close-up photo of a single plant leaf",
    "a photo of a diseased plant leaf",
]
OTHER_LABELS = [
    "a photo of an animal", "a photo of a person", "a photo of food or fruit",
    "a photo of a flower", "a photo of a whole tree or garden",
    "a photo of a household object", "a photo of a vehicle",
    "a photo of a building", "a screenshot or document", "a drawing",
]


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    model = tf.keras.models.load_model("plant_model_finetuned.keras")
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    with open("class_names.json") as f:
        classes = json.load(f)
    return model, clip, processor, classes


def leaf_score(image, clip, processor):
    inputs = processor(text=LEAF_LABELS + OTHER_LABELS, images=image,
                       return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = clip(**inputs).logits_per_image.softmax(dim=1)[0]
    return float(probs[:len(LEAF_LABELS)].sum())


def pretty(name):
    plant, disease = name.split("___")
    return plant.replace("_", " "), disease.replace("_", " ").strip()


st.title("Plant Disease Detector")
st.caption("Upload a clear photo of a single leaf.")

try:
    model, clip, processor, classes = load_models()
except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()

file = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Supported plants: " + ", ".join(sorted({pretty(c)[0] for c in classes})))
    st.stop()

try:
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
except Exception:
    st.error("This file could not be read as an image.")
    st.stop()

st.image(image, width=300)

with st.spinner("Checking for a leaf..."):
    score = leaf_score(image, clip, processor)

if score < 0.5:
    st.error("No clear leaf found. Please upload a close-up photo of one leaf.")
    st.stop()

with st.spinner("Analysing..."):
    x = tf.image.resize(np.array(image), (224, 224))[None, ...]
    probs = model.predict(x, verbose=0)[0]

top = np.argsort(probs)[::-1][:3]
plant, disease = pretty(classes[top[0]])
confidence = float(probs[top[0]])

if confidence < 0.70:
    st.warning("Can't identify this reliably. The plant may not be supported. "
               "Try one leaf, close up, on a plain background.")
    st.stop()

st.subheader(f"{plant}: {disease}")
st.metric("Model confidence", f"{confidence:.1%}")

st.write("Top 3 guesses")
for i in top:
    p, d = pretty(classes[i])
    st.progress(float(probs[i]), text=f"{p}: {d} ({probs[i]:.1%})")

st.caption("This model only knows the listed plants and can be wrong, "
           "even with high confidence. Confirm with an expert before treating crops.")