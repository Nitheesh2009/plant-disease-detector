import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import streamlit as st
import tensorflow as tf
import torch
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="Leaf Lab", page_icon="🌿",
                   initial_sidebar_state="expanded")

st.markdown("""<style>
.channel {border-bottom: 1px solid #1e1f22; padding-bottom: .7rem; font-size: 1.3rem; font-weight: 700;}
.msg {display: flex; gap: .8rem; margin: 1rem 0 .4rem;}
.avatar {width: 42px; height: 42px; border-radius: 50%; background: #5865f2;
  display: flex; align-items: center; justify-content: center; flex: none;}
.tag {background: #5865f2; color: white; border-radius: 4px; font-size: .65rem; padding: 1px 5px;}
.time {color: #949ba4; font-size: .75rem;}
.embed {background: #2b2d31; border-left: 4px solid; border-radius: 6px;
  padding: 1rem; margin-left: 3.4rem;}
.embed h4 {margin: 0; padding: 0 0 .5rem;}
.bar {background: #1e1f22; height: 8px; border-radius: 8px; margin: .3rem 0 .8rem;}
.bar div {background: #5865f2; height: 8px; border-radius: 8px;}
.stButton button {width: 100%; justify-content: flex-start; border: 0; border-radius: 6px;}
[data-testid="stFileUploaderDropzone"] {background: #383a40; border-radius: 10px;}
</style>""", unsafe_allow_html=True)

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


def pretty(name):
    plant, disease = name.split("___")
    return plant.replace("_", " "), disease.replace("_", " ").strip()


def analyse(image):
    inputs = processor(text=LEAF_LABELS + OTHER_LABELS, images=image,
                       return_tensors="pt", padding=True)
    with torch.no_grad():
        scores = clip(**inputs).logits_per_image.softmax(dim=1)[0]
    if float(scores[:len(LEAF_LABELS)].sum()) < 0.5:
        return {"title": "No leaf found", "color": "#f23f43",
                "text": "Upload a close-up photo of one leaf.", "guesses": []}

    x = tf.image.resize(np.array(image), (224, 224))[None, ...]
    probs = model.predict(x, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]

    if probs[top[0]] < 0.70:
        return {"title": "Not sure about this one", "color": "#f0b232",
                "text": "The plant may not be supported. Try one leaf, close up, "
                        "on a plain background.", "guesses": []}

    plant, disease = pretty(classes[top[0]])
    return {"title": f"{plant}: {disease}",
            "color": "#23a55a" if disease == "healthy" else "#f0b232",
            "text": "Model confidence for the top matches:",
            "guesses": [(": ".join(pretty(classes[i])), float(probs[i])) for i in top]}


def select(scan_id):
    st.session_state.selected = scan_id


def clear_history():
    st.session_state.history = {}
    st.session_state.selected = None


st.session_state.setdefault("history", {})
st.session_state.setdefault("selected", None)
st.session_state.setdefault("last_upload", None)

try:
    model, clip, processor, classes = load_models()
except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()

st.markdown('<div class="channel"># leaf-scan</div>', unsafe_allow_html=True)
file = st.file_uploader("Send a leaf photo", type=["jpg", "jpeg", "png"])

if file is None:
    st.session_state.last_upload = None
else:
    scan_id = hashlib.sha256(file.getvalue()).hexdigest()
    if scan_id != st.session_state.last_upload:
        if scan_id not in st.session_state.history:
            try:
                image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            except Exception:
                st.error("This file could not be read as an image.")
                st.stop()
            with st.spinner("Leaf Bot is typing..."):
                result = analyse(image)
            image.thumbnail((500, 500))
            result["image"] = image
            result["time"] = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%H:%M")
            st.session_state.history[scan_id] = result
        st.session_state.last_upload = scan_id
        st.session_state.selected = scan_id

with st.sidebar:
    st.subheader("🌿 Leaf Lab")
    st.caption("Scan history")
    if not st.session_state.history:
        st.caption("No scans yet.")
    for key, item in reversed(list(st.session_state.history.items())):
        st.button(f"# {item['title']}  ({item['time']})", key=key,
                  on_click=select, args=(key,),
                  type="primary" if key == st.session_state.selected else "secondary")
    if st.session_state.history:
        st.button("Clear history", on_click=clear_history)

scan = st.session_state.history.get(st.session_state.selected)


def bot_message(time=""):
    st.markdown('<div class="msg"><div class="avatar">🌿</div><div><b>Leaf Bot</b> '
                f'<span class="tag">BOT</span> <span class="time">{time}</span><br>'
                f'{"Here is what I found." if time else "Send me a photo of one leaf."}'
                '</div></div>', unsafe_allow_html=True)


if scan is None:
    bot_message()
    st.caption("Works with: " + ", ".join(sorted({pretty(c)[0] for c in classes})))
else:
    st.image(scan["image"], width=280)
    bot_message(scan["time"])
    bars = "".join(
        f'{name}: {p:.1%}<div class="bar"><div style="width:{p * 100:.1f}%"></div></div>'
        for name, p in scan["guesses"])
    st.markdown(f'<div class="embed" style="border-color:{scan["color"]}">'
                f'<h4>{scan["title"]}</h4><p>{scan["text"]}</p>{bars}</div>',
                unsafe_allow_html=True)

st.caption("Student prototype. It can be wrong, so confirm with an expert.")