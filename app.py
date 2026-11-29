import base64
import hashlib
import html
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="BinWise - AI Waste Sorting", page_icon="♻️", layout="wide")

# change this to the dataset you actually trained on
DATASET_NAME = "Garbage Classification V2 (Kaggle)"

DB_PATH = "binwise_history.db"
SAMPLE_DIR = "samples"

BIN_INFO = {
    "battery": {"bin": "Hazardous", "emoji": "🔋", "color": "#EF5350",
                "tip": "Never put batteries in regular bins. Take them to a battery or e-waste drop-off point."},
    "biological": {"bin": "Compost / organic", "emoji": "🍌", "color": "#66BB6A",
                   "tip": "Food and garden waste can be composted. Keep it separate from dry waste."},
    "cardboard": {"bin": "Recyclable", "emoji": "📦", "color": "#29B6F6",
                  "tip": "Flatten it and keep it dry. Remove tape and food residue."},
    "clothes": {"bin": "Reuse / textile", "emoji": "👕", "color": "#BA68C8",
                "tip": "Donate wearable clothes. Worn-out textiles can go to textile recycling."},
    "glass": {"bin": "Recyclable", "emoji": "🍾", "color": "#26C6DA",
              "tip": "Rinse it out. Wrap broken glass before disposing of it."},
    "metal": {"bin": "Recyclable", "emoji": "🥫", "color": "#78909C",
              "tip": "Rinse cans and crush them if possible to save space."},
    "paper": {"bin": "Recyclable", "emoji": "📄", "color": "#42A5F5",
              "tip": "Keep it clean and dry. Greasy or wet paper can't be recycled."},
    "plastic": {"bin": "Recyclable", "emoji": "🧴", "color": "#FFCA28",
                "tip": "Rinse it and check the recycling number on the bottom."},
    "shoes": {"bin": "Reuse / textile", "emoji": "👟", "color": "#FF9800",
              "tip": "Donate pairs in good condition. Otherwise look for a shoe or textile recycling point."},
    "trash": {"bin": "General waste", "emoji": "🗑️", "color": "#A1887F",
              "tip": "This goes in the general waste bin. Check if any part can be separated first."},
}
DEFAULT_INFO = {"bin": "Unknown", "emoji": "❓", "color": "#757575",
                "tip": "Check your local waste rules."}

# the five bins shown under the result (name must match BIN_INFO["bin"])
BINS = [
    ("Recyclable", "♻️", "#29B6F6"),
    ("Compost / organic", "🍌", "#66BB6A"),
    ("Hazardous", "⚠️", "#EF5350"),
    ("Reuse / textile", "👕", "#BA68C8"),
    ("General waste", "🗑️", "#A1887F"),
]

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; max-width: 1150px;}
.stApp {
  background:
    radial-gradient(1100px 560px at 8% -8%, rgba(57,255,136,0.10), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(0,229,255,0.08), transparent 60%),
    #07110C;
}

/* ---------- hero ---------- */
@keyframes heroIn {0% {transform: translateY(10px) scale(.97); opacity: 0;} 100% {transform: none; opacity: 1;}}
.hero {text-align: center; padding: 1.8rem 1rem; border-radius: 20px; margin-bottom: 1rem;
       background: linear-gradient(135deg, rgba(57,255,136,.13), rgba(0,229,255,.07));
       border: 1px solid rgba(57,255,136,.35);
       box-shadow: 0 0 30px rgba(57,255,136,.12), inset 0 0 30px rgba(57,255,136,.05);
       animation: heroIn .6s ease-out both;}
.hero-title {font-size: 2.6rem; font-weight: 800; text-shadow: 0 0 22px rgba(57,255,136,.55);}
.hero p {margin: .2rem 0 0 0; opacity: .85;}
.pill {display: inline-block; background: rgba(255,255,255,0.22); padding: 0.2rem 0.8rem;
       border-radius: 999px; font-size: 0.9rem; margin-top: 0.5rem;}
.pp {margin-bottom: 0.5rem;}
.step {display: flex; align-items: center; gap: 0.7rem; margin: 0.55rem 0;}
.step-num {background: rgba(57,255,136,.18); color: #39FF88; border-radius: 50%; width: 26px; height: 26px;
           display: inline-flex; align-items: center; justify-content: center;
           font-weight: 700; font-size: 0.85rem; flex-shrink: 0; border: 1px solid rgba(57,255,136,.4);}

/* ---------- buttons ---------- */
div.stButton > button, div.stDownloadButton > button, [data-testid="stFileUploader"] button {
  background: linear-gradient(135deg, #39FF88, #00E5A8); color: #04130B; font-weight: 700;
  border: none; border-radius: 999px; padding: .45rem 1.2rem;
  transition: transform .15s ease, box-shadow .2s ease, filter .2s ease;}
div.stButton > button p, div.stDownloadButton > button p,
[data-testid="stFileUploader"] button p {color: #04130B; font-weight: 700;}
div.stButton > button:hover, div.stDownloadButton > button:hover,
[data-testid="stFileUploader"] button:hover {
  transform: translateY(-2px) scale(1.04); box-shadow: 0 6px 22px rgba(57,255,136,.5);
  filter: brightness(1.07); color: #04130B;}
div.stButton > button:active, div.stDownloadButton > button:active,
[data-testid="stFileUploader"] button:active {transform: scale(.96);}

/* ---------- tabs as pills ---------- */
.stTabs [data-baseweb="tab-list"] {gap: 8px; border-bottom: none;}
.stTabs [data-baseweb="tab"] {background: rgba(57,255,136,.07); border: 1px solid rgba(57,255,136,.25);
  border-radius: 999px; padding: .35rem 1rem; height: auto; transition: all .2s ease;}
.stTabs [data-baseweb="tab"]:hover {background: rgba(57,255,136,.16); transform: translateY(-1px);}
.stTabs [aria-selected="true"] {background: linear-gradient(135deg, #39FF88, #00E5A8);
  box-shadow: 0 0 16px rgba(57,255,136,.45);}
.stTabs [aria-selected="true"] p {color: #04130B !important; font-weight: 700;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---------- upload zone and metrics ---------- */
[data-testid="stFileUploaderDropzone"] {border: 2px dashed rgba(57,255,136,.45); border-radius: 16px;
  background: rgba(57,255,136,.05); transition: all .2s ease;}
[data-testid="stFileUploaderDropzone"]:hover {border-color: #39FF88; background: rgba(57,255,136,.1);
  box-shadow: 0 0 18px rgba(57,255,136,.2);}
[data-testid="stMetric"] {background: rgba(57,255,136,.06); border: 1px solid rgba(57,255,136,.25);
  border-radius: 14px; padding: .8rem 1rem;}

/* ---------- scan effect ---------- */
.scanbox {position: relative; overflow: hidden; border-radius: 14px;
  border: 1px solid rgba(57,255,136,.3); margin-top: .6rem;}
.scanbox img {width: 100%; display: block;}
.scanline {position: absolute; left: 0; right: 0; top: 0; height: 3px;
  background: linear-gradient(90deg, transparent, #39FF88, transparent);
  box-shadow: 0 0 18px 4px rgba(57,255,136,.8);}

/* ---------- bins ---------- */
.bins {display: flex; gap: .7rem; justify-content: center; flex-wrap: wrap; margin: .8rem 0 .2rem 0;}
.bin {width: 76px; text-align: center; opacity: .3; transition: opacity .3s ease;}
.bin.on {opacity: 1;}
.bin .lid {width: 58px; height: 9px; margin: 0 auto 2px auto; border-radius: 6px 6px 2px 2px;
  background: var(--c); transform-origin: left bottom;}
.bin .bbody {width: 52px; height: 58px; margin: 0 auto; background-color: var(--c);
  background-image: linear-gradient(180deg, rgba(255,255,255,.28), rgba(0,0,0,.28));
  clip-path: polygon(6% 0, 94% 0, 84% 100%, 16% 100%);
  display: flex; align-items: center; justify-content: center; font-size: 1.4rem;}
.bin .blabel {font-size: .68rem; margin-top: .3rem; opacity: .9;}

/* ---------- badges ---------- */
.badges {display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: .8rem; margin: .4rem 0 1rem 0;}
.badge {border-radius: 14px; padding: .8rem .6rem; text-align: center;
  border: 1px solid rgba(255,255,255,.08); background: rgba(255,255,255,.03);
  filter: grayscale(1); opacity: .55; transition: transform .2s ease;}
.badge.ok {filter: none; opacity: 1; border-color: rgba(57,255,136,.5);
  background: rgba(57,255,136,.08); box-shadow: 0 0 18px rgba(57,255,136,.18);}
.badge.ok:hover {transform: translateY(-3px) scale(1.03);}
.badge .be {font-size: 1.8rem;}
.badge .bn {font-weight: 700;}
.badge .bd {font-size: .75rem; opacity: .8;}
.badge .bp {font-size: .72rem; margin-top: .2rem; opacity: .9;}

@media (prefers-reduced-motion: reduce) {
  .hero, .pp, .scanline, .bin, .bin .lid {animation: none !important;}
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


# ---------- achievements ----------
def compute_badges(df):
    total = len(df)
    recyc = int((df["Bin"] == "Recyclable").sum()) if total else 0
    kinds = int(df["Category"].nunique()) if total else 0
    haz = bool((df["Bin"] == "Hazardous").any()) if total else False
    return [
        {"emoji": "🌱", "name": "First Scan", "desc": "Scan your first item",
         "ok": total >= 1, "prog": f"{min(total, 1)}/1"},
        {"emoji": "♻️", "name": "Recycler", "desc": "Scan 5 recyclable items",
         "ok": recyc >= 5, "prog": f"{min(recyc, 5)}/5"},
        {"emoji": "🧭", "name": "Explorer", "desc": "Find 5 different categories",
         "ok": kinds >= 5, "prog": f"{min(kinds, 5)}/5"},
        {"emoji": "⚠️", "name": "Hazard Hunter", "desc": "Spot a hazardous item",
         "ok": haz, "prog": "1/1" if haz else "0/1"},
        {"emoji": "🔥", "name": "Sorting Pro", "desc": "Scan 10 items",
         "ok": total >= 10, "prog": f"{min(total, 10)}/10"},
        {"emoji": "🏆", "name": "Eco Champion", "desc": "Scan 25 items",
         "ok": total >= 25, "prog": f"{min(total, 25)}/25"},
    ]


def badges_html(badges):
    cards = ""
    for b in badges:
        cls = "badge ok" if b["ok"] else "badge"
        status = "Unlocked ✓" if b["ok"] else b["prog"]
        cards += (f"<div class='{cls}'><div class='be'>{b['emoji']}</div>"
                  f"<div class='bn'>{b['name']}</div><div class='bd'>{b['desc']}</div>"
                  f"<div class='bp'>{status}</div></div>")
    return f"<div class='badges'>{cards}</div>"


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


def bins_html(active, uid):
    """Five bins; the matching one glows and its lid opens."""
    css = (
        "<style>"
        "@keyframes bp" + uid + "{from{filter:drop-shadow(0 0 5px var(--c))}"
        "to{filter:drop-shadow(0 0 20px var(--c))}}"
        "@keyframes lo" + uid + "{to{transform:rotate(-28deg) translateY(-3px)}}"
        "</style>"
    )
    items = ""
    for name, emoji, color in BINS:
        on = name == active
        cls = "bin on" if on else "bin"
        style = f"--c:{color};"
        lid_style = ""
        if on:
            style += f"animation:bp{uid} 1.1s ease-in-out infinite alternate;"
            lid_style = f"animation:lo{uid} .5s ease-out .5s forwards;"
        items += (f"<div class='{cls}' style='{style}'><div class='lid' style='{lid_style}'></div>"
                  f"<div class='bbody'>{emoji}</div><div class='blabel'>{html.escape(name)}</div></div>")
    return css + f"<div class='bins'>{items}</div>"


def scan_preview_html(image, uid):
    """Image preview with a scan line that sweeps over it."""
    preview = image.copy()
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    css = (
        "<style>"
        "@keyframes sc" + uid + "{0%{top:0}50%{top:calc(100% - 3px)}100%{top:0}}"
        "@keyframes fo" + uid + "{to{opacity:0}}"
        "</style>"
    )
    line = ("<div class='scanline' style='animation:sc" + uid + " 1.6s ease-in-out 2, fo"
            + uid + " .3s ease 3.2s forwards;'></div>")
    return css + f"<div class='scanbox'><img src='data:image/jpeg;base64,{b64}'/>{line}</div>"


# ---------- samples ----------
def find_samples():
    """Images inside the 'samples' folder (max 5)."""
    if not os.path.isdir(SAMPLE_DIR):
        return []
    files = [f for f in sorted(os.listdir(SAMPLE_DIR))
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [os.path.join(SAMPLE_DIR, f) for f in files][:5]


@st.cache_data(show_spinner=False)
def make_thumb(path, mtime):
    """Small cached thumbnail so the sample row loads instantly."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((160, 160))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def sample_label(path):
    name = os.path.splitext(os.path.basename(path))[0]
    return name.replace("_", " ").replace("-", " ").capitalize()


def set_sample(path):
    st.session_state.sample_path = path


def clear_sample():
    st.session_state.sample_path = None


def open_image(raw):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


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


# session state
for key in ("last_hash", "last_user_hash", "sample_path"):
    if key not in st.session_state:
        st.session_state[key] = None

# hero banner
st.markdown(
    "<div class='hero'><div class='hero-title'>♻️ "
    + typed("BinWise", "hero", 0.2, "2.6rem", "800", "#39FF88", 0.08)
    + "</div><p>Upload, capture, or pick a sample to get AI-powered waste sorting recommendations</p></div>",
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
    img_hash = None
    show_preview = False
    sample_active = False
    uid = "idle"

    with left:
        with st.container(border=True):
            st.markdown(heading("Capture or Upload", "cap"), unsafe_allow_html=True)
            up_tab, cam_tab = st.tabs(["⬆️ Upload", "📷 Camera"])
            with up_tab:
                uploaded = st.file_uploader(
                    "Click or drag to upload an image", type=["jpg", "jpeg", "png"])
            with cam_tab:
                photo = st.camera_input("Take a photo")

            user_file = uploaded if uploaded is not None else photo
            user_raw = user_file.getvalue() if user_file is not None else None
            user_hash = hashlib.md5(user_raw).hexdigest() if user_raw else None
            if user_hash and user_hash != st.session_state.last_user_hash:
                st.session_state.last_user_hash = user_hash
                st.session_state.sample_path = None  # a new upload or photo wins over a sample

            samples = find_samples()
            if samples:
                st.markdown("**No image handy? Try a sample:**")
                cols = st.columns(len(samples))
                for i, (col, path) in enumerate(zip(cols, samples)):
                    with col:
                        st.image(make_thumb(path, os.path.getmtime(path)), width=90)
                        st.button(sample_label(path)[:12], key=f"sample_{i}",
                                  on_click=set_sample, args=(path,))

            sample_path = st.session_state.sample_path
            raw = None
            if sample_path and os.path.exists(sample_path):
                with open(sample_path, "rb") as f:
                    raw = f.read()
                sample_active = True
                show_preview = True
            elif user_raw:
                raw = user_raw
                show_preview = uploaded is not None  # the camera widget already shows its own photo

            if raw:
                image = open_image(raw)
                img_hash = hashlib.md5(raw).hexdigest()
                uid = img_hash[:8]

            if image is not None and show_preview:
                st.markdown(scan_preview_html(image, uid), unsafe_allow_html=True)
            if sample_active:
                st.button("✖ Clear sample", on_click=clear_sample)

    with right:
        with st.container(border=True):
            st.markdown(heading("Analysis Results", uid), unsafe_allow_html=True)

            if image is None:
                st.markdown("""
                <div style="text-align:center; font-size:3rem; opacity:0.4; margin-top:1rem;">♻️</div>
                <p style="text-align:center; opacity:0.7;">Upload, capture, or pick a sample to get started</p>
                <div class="step"><span class="step-num">1</span> Take a photo or upload an image</div>
                <div class="step"><span class="step-num">2</span> The AI analyzes the item</div>
                <div class="step"><span class="step-num">3</span> The matching bin lights up</div>
                <div class="step"><span class="step-num">4</span> Earn badges on the Dashboard</div>
                """, unsafe_allow_html=True)
                st.markdown(bins_html(None, "idle"), unsafe_allow_html=True)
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
                    f"align-items:center;justify-content:center;font-weight:700;font-size:1.25rem;color:white;'>"
                    f"{confidence:.0f}%</div></div>"
                )
                card = (
                    f"<div style='background:linear-gradient(135deg,{c},{c}AA);border-radius:16px;"
                    f"padding:1.3rem 1.5rem;color:white;display:flex;align-items:center;"
                    f"justify-content:space-between;gap:1rem;box-shadow:0 0 28px {c}66;'>"
                    f"<div><div style='font-size:2.6rem;line-height:1;'>{info['emoji']}</div>"
                    f"<div style='margin-top:0.3rem;'>{label_html}</div>{pill_html}</div>{ring_html}</div>"
                )
                st.markdown(pop(card, uid + "c", 0.1), unsafe_allow_html=True)

                tip_html = (
                    "<div style='background:rgba(57,255,136,.08);border:1px solid rgba(57,255,136,.35);"
                    "color:#CFF5DD;border-radius:12px;padding:0.9rem 1rem;margin:0.8rem 0;'>💡 "
                    + typed(info["tip"], uid, d3, "1rem", "400", "inherit", 0.015)
                    + "</div>"
                )
                st.markdown(tip_html, unsafe_allow_html=True)

                st.markdown("**Drop it in the glowing bin**")
                st.markdown(bins_html(info["bin"], uid), unsafe_allow_html=True)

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
                    before = {b["name"] for b in compute_badges(load_history()) if b["ok"]}
                    add_scan(label.capitalize(), confidence, info["bin"])
                    for b in compute_badges(load_history()):
                        if b["ok"] and b["name"] not in before:
                            st.toast(f"{b['emoji']} Badge unlocked: {b['name']}!")
                    if info["bin"] == "Recyclable" and confidence >= 80:
                        st.balloons()

# ---------------- Dashboard ----------------
with tab_dash:
    st.markdown(heading("Your Sorting Dashboard", "dash"), unsafe_allow_html=True)
    df = load_history()

    badges = compute_badges(df)
    st.markdown(f"**Achievements: {sum(b['ok'] for b in badges)}/{len(badges)} unlocked**")
    st.markdown(badges_html(badges), unsafe_allow_html=True)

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
4. The category with the highest probability is shown, along with a disposal tip and the
   bin it belongs in.
5. **Grad-CAM** highlights the image regions that influenced the decision.
6. Every scan (time, category, confidence, bin type) is stored in an **SQLite database**
   and summarised on the Dashboard, where achievement badges are unlocked from your scan history.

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