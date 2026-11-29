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
    """Uses the 'samples' folder if it exists, otherwise images in the main folder."""
    folder = "samples" if os.path.isdir("samples") else "."
    files = [f for f in sorted(os.listdir(folder))
             if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return [os.path.join(folder, f) for f in files][:5]


def set_sample(path):
    st.session_state.sample_path = path


def clear_sample():
    st.session_state.sample_path = None


def open_image(raw):
    return ImageOps.exif_transpose(Image.open(