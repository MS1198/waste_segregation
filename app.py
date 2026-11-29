import hashlib
import html
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="BinWise - AI Waste Sorting", page_icon="♻️", layout="wide")

# change this to the dataset you actually trained on
DATASET_NAME = "Garbage Classification V2 (Kaggle)"

DB_PATH = "binwise_history.db"

BIN_INFO = {
    "battery": {"bin": "Hazardous", "emoji": "🔋", "color": "#C62828",
                "tip": "Never put batteries in regular bins. Take them to a battery or e-waste drop-off point."},
    "biological": {"bin": "Compost / organic", "emoji": "🍌", "color": "#558B2F",
                   "tip": "Food and garden waste can be composted. Keep it separate from dry waste."},
    "cardboard": {"bin": "Recyclable", "emoji": "📦", "color": "#2E7D32",
                  "tip": "Flatten it and keep it dry. Remove tape and food residue."},
    "clothes": {"bin": "Reuse / textile", "emoji": "👕", "color": "#8E24AA",
                "tip": "Donate wearable clothes. Worn-out textiles can go to textile recycling."},
    "glass": {"bin": "Recyclable", "emoji": "🍾", "color": "#00897B",
              "tip": "Rinse it out. Wrap broken glass before disposing of it."},
    "metal": {"bin": "Recyclable", "emoji": "🥫", "color": "#546E7A",
              "tip": "Rinse cans and crush them if possible to save space."},
    "paper": {"bin": "Recyclable", "emoji": "📄", "color": "#1E88E5",
              "tip": "Keep it clean and dry. Greasy or wet paper can't be recycled."},
    "plastic": {"bin": "Recyclable", "emoji": "🧴", "color": "#F9A825",
                "tip": "Rinse it and check the recycling number on the bottom."},
    "shoes": {"bin": "Reuse / textile", "emoji": "👟", "color": "#EF6C00",
              "tip": "Donate pairs in good condition. Otherwise look for a shoe or textile recycling point."},
    "trash": {"bin": "General waste", "emoji": "🗑️", "color": "#6D4C41",
              "tip": "This goes in the general waste bin. Check if any part can be separated first."},
}
DEFAULT_INFO = {"bin": "Unknown", "emoji": "❓", "color": "#757575",
                "tip": "Check your local waste rules."}

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1150px;}
@keyframes heroPop {0% {transform: scale(.94); opacity: 0;} 100% {transform: scale(1); opacity: 1;}}
.hero {background: linear-gradient(135deg, #1B5E20 0%, #43A047 55%, #81C784 100%);
       border-radius: 18px; padding: 1.8rem 1rem; text-align: center; color: white;
       margin-bottom: 1rem; box-shadow: 0 6px 18px rgba(46,125,50,0.25);
       animation: heroPop .6s ease-out both;}
.hero p {margin: 0; opacity: 0.92;}
.pill {display: inline-block; background: rgba(255,255,255,0.22); padding: 0.2rem 0.8rem;
       border-radius: 999px; font-size: 0.9rem; margin-top: 0.5rem;}
.pp {margin-bottom: 0.5rem;}
.step {display: flex; align-items: center; gap: 0.7rem; margin: 0.55rem 0;}
.step-num {background: #C8E6C9; color: #2E7D32; border-radius: 50%; width: 26px; height: 26px;
           display: inline-flex; align-items: center; justify-content: center;
           font-weight: 600; font-size: 0.85rem; flex-shrink: 0;}
div.stButton > button, div.stDownloadButton > button {
    background: #43A047; color: white; border: none; border-radius: 8px;}
@media (prefers-reduced-motion: reduce) {
  .hero, .pp {animation: none !important; opacity: 1 !important;}
  .tw span {animation: none !important; opacity: 1 !important;}
}
</style>
""", unsafe_allow_html=True)


# ---------- database (SQLite, built into Python) ----------
def init_db():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scanned_at TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                bin TEXT NOT NULL
            )
        """)
        conn.commit()


def add_scan(category, confidence, bin_type):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            "INSERT INTO scans (scanned_at, category, confidence, bin) VALUES (?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), category, round(confidence, 1), bin_type),
        )
        conn.commit()


def load_history():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query(
            'SELECT scanned_at AS "Time", category AS "Category", '
            'confidence AS "Confidence (%)", bin AS "Bin" '
            "FROM scans ORDER BY id DESC",
            conn,
        )


def count_scans():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]


def clear_history():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("DELETE FROM scans")
        conn.commit()


init_db()


# ---------- animation helpers (pure CSS, no extra libraries) ----------
def tdur(text, per_char=0.03):
    return len(text) * per_char


def typed(text, uid, delay=0.0, size="1rem", weight="400", color="inherit", per_char=0.03):
    """Characters appear one by one, like it is being typed."""
    spans = "".join(
        f"<span class='ty{uid}' style='animation-delay:{delay + i * per_char:.3f}s'>{html.escape(ch)}</span>"
        for i, ch in enumerate(text)
    )
    return (
        f"<style>@keyframes ky{uid}{{to{{opacity:1}}}}"
        f".ty{uid}{{opacity:0;animation:ky{uid} .01s linear forwards}}</style>"
        f"<span class='tw' style='font-size:{size};font-weight:{weight};color:{color};'>{spans}</span>"
    )


def pop(inner, uid, delay=0.0, origin="left center"):
    """Content scales in with a small bounce."""
    return (
        f"<style>@keyframes pop_{uid}{{0%{{transform:scale(.8);opacity:0}}"
        f"60%{{transform:scale(1.06);opacity:1}}100%{{transform:scale(1);opacity:1}}}}</style>"
        f"<div class='pp' style='transform-origin:{origin};animation:pop_{uid} .5s ease-out {delay}s both;'>{inner}</div>"
    )


def heading(text, uid, size="1.6rem"):
    return pop(typed(text, uid, 0.1, size, "700", "inherit", 0.04), uid + "h")


# ---------- model (TensorFlow is imported lazily so the page can draw first) ----------
def get_class_names():
    with open("class_names.json") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_model():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # imported here, not at the top, so the UI appears quickly

    class_names = get_class_names()

    # rebuild the exact same architecture used in training
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights=None)
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.load_weights("waste.weights.h5")

    # handles needed for the Grad-CAM heatmap
    gap = next(l for l in model.layers
               if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    dense = model.layers[-1]

    # warm-up: the very first prediction is always slower, so do it now
    model(np.zeros((1, 224, 224, 3), dtype=np.float32), training=False)
    return model, class_names, base_model, gap, dense


def to_array(image):
    img = image.convert("RGB").resize((224, 224))
    # the model already includes MobileNetV2 preprocessing, so feed raw 0-255 pixels
    return img, np.expand_dims(np.array(img, dtype=np.float32), axis=0)


def make_heatmap(arr, class_index, base_model, gap, dense):
    """Grad-CAM: which image regions pushed the model toward this class."""
    try:
        import tensorflow as tf
        x = tf.keras.applications.mobilenet_v2.preprocess_input(tf.convert_to_tensor(arr))
        with tf.GradientTape() as tape:
            tape.watch(x)
            conv_out = base_model(x, training=False)
            preds = dense(gap(conv_out))
            score = preds[:, class_index]
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.reduce_sum(conv_out[0] * weights[0], axis=-1)
        cam = tf.nn.relu(cam).numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam
    except Exception:
        return None


def overlay_heatmap(img, cam, alpha=0.45):
    w, h = img.size
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((w, h), Image.BILINEAR)
    c = np.asarray(cam_img, dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4 * c - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * c - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * c - 1), 0, 1)
    heat = np.stack([r, g, b], axis=-1) * 255
    out = (1 - alpha) * np.asarray(img, dtype=np.float32) + alpha * heat
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


# session state (only used to avoid saving the same photo twice on reruns)
if "last_hash" not in st.session_state:
    st.session_state.last_hash = None

# hero banner
st.markdown(
    "<div class='hero'><div style='font-size:2.4rem;font-weight:800;'>♻️ "
    + typed("BinWise", "hero", 0.2, "2.4rem", "800", "white", 0.08)
    + "</div><p>Upload or capture an image to get AI-powered waste sorting recommendations</p></div>",
    unsafe_allow_html=True,
)

class_names = get_class_names()

with st.sidebar:
    st.markdown("## ♻️ BinWise")
    st.caption("AI-powered waste sorting")
    st.markdown("**Model:** MobileNetV2 (transfer learning)")
    st.markdown(f"**Categories ({len(class_names)}):** "
                + ", ".join(c.capitalize() for c in class_names))
    st.divider()
    show_cam = st.toggle("Show what the model looked at (Grad-CAM)", value=True)

tab_app, tab_dash, tab_about = st.tabs(["🔍 Try App", "📊 Dashboard", "ℹ️ About"])

# ---------------- Try App ----------------
with tab_app:
    left, right = st.columns(2, gap="large")
    image = None
    source = None
    img_hash = None

    with left:
        with st.container(border=True):
            st.markdown(heading("Capture or Upload", "cap"), unsafe_allow_html=True)
            up_tab, cam_tab = st.tabs(["⬆️ Upload", "📷 Camera"])
            with up_tab:
                uploaded = st.file_uploader(
                    "Click or drag to upload an image", type=["jpg", "jpeg", "png"])
                if uploaded is not None:
                    st.image(Image.open(uploaded).convert("RGB"), caption="Your image")
            with cam_tab:
                photo = st.camera_input("Take a photo")

            source = uploaded if uploaded is not None else photo
            if source is not None:
                image = Image.open(source).convert("RGB")
                img_hash = hashlib.md5(source.getvalue()).hexdigest()

    with right:
        with st.container(border=True):
            # a new image gives a new uid, which replays the animations
            uid = img_hash[:8] if img_hash else "idle"
            st.markdown(heading("Analysis Results", uid), unsafe_allow_html=True)

            if image is None:
                st.markdown("""
                <div style="text-align:center; font-size:3rem; opacity:0.4; margin-top:1rem;">♻️</div>
                <p style="text-align:center; opacity:0.7;">Upload or capture an image to get started</p>
                <div class="step"><span class="step-num">1</span> Take a photo or upload an image</div>
                <div class="step"><span class="step-num">2</span> The AI analyzes the item</div>
                <div class="step"><span class="step-num">3</span> Get a disposal recommendation</div>
                <div class="step"><span class="step-num">4</span> See your sorting stats on the Dashboard</div>
                """, unsafe_allow_html=True)
            else:
                with st.spinner("Loading the AI model (slow only the first time)..."):
                    model, _, base_model, gap, dense = load_model()

                img224, arr = to_array(image)
                probs = model(arr, training=False).numpy()[0]
                idx = int(np.argmax(probs))
                label = class_names[idx]
                confidence = float(probs[idx]) * 100
                info = BIN_INFO.get(label.lower(), DEFAULT_INFO)
                c = info["color"]

                # animation timeline: label, then "Goes in", then the tip
                d1 = 0.35
                pill_text = f"Goes in: {info['bin']}"
                d2 = d1 + tdur(label, 0.04) + 0.1
                d3 = d2 + tdur(pill_text, 0.025) + 0.1

                label_html = typed(label.capitalize(), uid, d1, "1.8rem", "700", "white", 0.04)
                pill_html = pop("<div class='pill'>" + typed(pill_text, uid, d2, "0.9rem", "400", "white", 0.025)
                                + "</div>", uid + "p", d2)
                ring_html = (
                    f"<div style='width:110px;height:110px;border-radius:50%;flex-shrink:0;"
                    f"background:conic-gradient(#fff {confidence:.0f}%, rgba(255,255,255,0.25) 0);"
                    f"display:flex;align-items:center;justify-content:center;'>"
                    f"<div style='width:84px;height:84px;border-radius:50%;background:{c};display:flex;"
                    f"align-items:center;justify-content:center;font-weight:700;font-size:1.25rem;'>"
                    f"{confidence:.0f}%</div></div>"
                )
                card = (
                    f"<div style='background:linear-gradient(135deg,{c},{c}CC);border-radius:16px;"
                    "padding:1.3rem 1.5rem;color:white;display:flex;align-items:center;"
                    "justify-content:space-between;gap:1rem;'>"
                    f"<div><div style='font-size:2.6rem;line-height:1;'>{info['emoji']}</div>"
                    f"<div style='margin-top:0.3rem;'>{label_html}</div>{pill_html}</div>{ring_html}</div>"
                )
                st.markdown(pop(card, uid + "c", 0.1), unsafe_allow_html=True)

                tip_html = (
                    "<div style='background:#E6F0FA;color:#0B4F8A;border-radius:10px;"
                    "padding:0.9rem 1rem;margin:0.8rem 0;'>💡 "
                    + typed(info["tip"], uid, d3, "1rem", "400", "inherit", 0.015)
                    + "</div>"
                )
                st.markdown(tip_html, unsafe_allow_html=True)

                if confidence < 60:
                    st.warning("The model isn't very sure about this one. "
                               "Try a clearer photo on a plain background.")

                st.markdown("**Top 3 predictions**")
                for i in np.argsort(probs)[::-1][:3]:
                    st.progress(float(probs[i]),
                                text=f"{class_names[i].capitalize()}: {probs[i] * 100:.1f}%")

                with st.expander("All class probabilities"):
                    st.bar_chart({n.capitalize(): float(p) for n, p in zip(class_names, probs)})

                if show_cam:
                    cam = make_heatmap(arr, idx, base_model, gap, dense)
                    if cam is not None:
                        st.markdown("**What the model looked at**")
                        st.image(overlay_heatmap(img224, cam),
                                 caption="Red/yellow = regions that influenced the prediction most")
                    else:
                        st.caption("Heatmap unavailable for this image.")

                # save to the database once per new image (reruns shouldn't duplicate it)
                if img_hash != st.session_state.last_hash:
                    st.session_state.last_hash = img_hash
                    add_scan(label.capitalize(), confidence, info["bin"])
                    if info["bin"] == "Recyclable" and confidence >= 80:
                        st.balloons()

# ---------------- Dashboard ----------------
with tab_dash:
    st.markdown(heading("Your Sorting Dashboard", "dash"), unsafe_allow_html=True)
    df = load_history()

    if df.empty:
        st.info("Nothing scanned yet. Classify an item in the Try App tab and your stats will appear here.")
    else:
        st.caption("Scans are saved in a SQLite database (binwise_history.db), "
                   "so they stay after you refresh the page.")
        recyclable_pct = (df["Bin"] == "Recyclable").mean() * 100

        c1, c2, c3 = st.columns(3)
        c1.metric("Items scanned", len(df))
        c2.metric("Recyclable", f"{recyclable_pct:.0f}%")
        c3.metric("Most common", df["Category"].mode()[0])

        ch1, ch2 = st.columns(2)
        with ch1:
            st.markdown("**Items by category**")
            st.bar_chart(df["Category"].value_counts())
        with ch2:
            st.markdown("**Items by bin type**")
            st.bar_chart(df["Bin"].value_counts())

        st.markdown("**History (newest first)**")
        st.dataframe(df)

        d1c, d2c = st.columns(2)
        with d1c:
            st.download_button("Download history (CSV)", df.to_csv(index=False),
                               file_name="binwise_history.csv", mime="text/csv")
        with d2c:
            if st.button("Clear history"):
                clear_history()
                st.session_state.last_hash = None
                st.rerun()

# ---------------- About ----------------
with tab_about:
    st.markdown(heading("About this project", "about"), unsafe_allow_html=True)
    st.markdown(f"""
**BinWise** classifies a photo of a waste item into one of {len(class_names)} categories:
{", ".join(c.capitalize() for c in class_names)}.

**How it works**
1. Your image is resized to 224×224 pixels.
2. **MobileNetV2**, a CNN pretrained on ImageNet, extracts visual features
   (edges, textures, shapes).
3. A small classification layer that I trained on the {DATASET_NAME} dataset turns
   those features into probabilities for each category.
4. The category with the highest probability is shown, along with a disposal tip.
5. **Grad-CAM** highlights the image regions that influenced the decision.
6. Every scan (time, category, confidence, bin type) is stored in an **SQLite database**
   and summarised on the Dashboard.

**Technique:** transfer learning with a pretrained MobileNetV2 base, fine-tuning of its top
layers, data augmentation (flip, rotation, zoom, colour jitter), dropout, and class weights
to handle imbalanced classes.

**Limitations:** the model only knows what its training data showed it, so unusual items,
cluttered photos, or several items in one image can reduce accuracy.
The app classifies one item per image.
""")

with st.sidebar:
    st.metric("Scans stored in database", count_scans())

# warm up the model last, after the whole page has drawn
if not st.session_state.get("warmed"):
    with st.spinner("Warming up the AI model..."):
        load_model()
    st.session_state.warmed = True