"""
Urdu podcast emotion app (Task 5).

Upload a CSV with columns  start_s, transcript  ->  predicted emotion for every clip,
emotion share per 5-minute bin, and a per-clip timeline.

Model = the best model from Task 2:
  text encoder  intfloat/multilingual-e5-base  (downloaded from Hugging Face on first start)
  + our MLP     emotion_mlp.pt                 (trained weights, in this repo)
  + settings    emotion_settings.json          (classes + standardisation numbers)
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="Urdu Podcast Emotions", layout="wide")


# ---------- same MLP as in the Task 2 notebook ----------
class MLP(nn.Module):
    def __init__(self, n_in, n_classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_in, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes))

    def forward(self, x):
        return self.layers(x)


# ---------- load everything ONCE (cached between users and reruns) ----------
@st.cache_resource
def load_models():
    settings = json.load(open("emotion_settings.json"))
    tokenizer = AutoTokenizer.from_pretrained(settings["encoder"])
    encoder = AutoModel.from_pretrained(settings["encoder"]).eval()
    classes = settings["classes"]
    mlp = MLP(768, len(classes))
    mlp.load_state_dict(torch.load("emotion_mlp.pt", map_location="cpu"))
    mlp.eval()
    return settings, tokenizer, encoder, mlp


@torch.no_grad()
def predict(texts, settings, tokenizer, encoder, mlp, progress, batch_size=16):
    mean = np.array(settings["scaler_mean"], dtype=np.float32)
    scale = np.array(settings["scaler_scale"], dtype=np.float32)
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = [settings["prefix"] + t for t in texts[i:i + batch_size]]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = encoder(**enc).last_hidden_state                       # (batch, tokens, 768)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (hidden * mask).sum(1) / mask.sum(1)                       # mean pooling (as in Task 1)
        x = (emb.numpy() - mean) / scale                                 # same standardisation as training
        logits = mlp(torch.tensor(x, dtype=torch.float32))
        predictions += [settings["classes"][k] for k in logits.argmax(1).tolist()]
        progress.progress(min(1.0, (i + batch_size) / len(texts)),
                          text=f"Classifying clips {min(i + batch_size, len(texts))}/{len(texts)}")
    return predictions


# ---------- page ----------
st.title("Emotions in an Urdu podcast")
st.write("Upload a CSV of a transcribed episode with at least the columns **start_s** and **transcript**.")

file = st.file_uploader("Episode CSV", type="csv")
if file is None:
    st.stop()

df = pd.read_csv(file, encoding="utf-8-sig")
missing = [c for c in ["start_s", "transcript"] if c not in df.columns]
if missing:
    st.error(f"Missing column(s): {', '.join(missing)}. The CSV must contain 'start_s' and 'transcript'.")
    st.stop()

df = df.dropna(subset=["start_s"]).sort_values("start_s").reset_index(drop=True)
df["transcript"] = df["transcript"].fillna("").astype(str)
st.write(f"{len(df)} clips, about {df.start_s.max() / 60:.0f} minutes.")

with st.spinner("Loading model (only slow the first time)..."):
    settings, tokenizer, encoder, mlp = load_models()

start = time.time()
progress = st.progress(0.0, text="Classifying clips...")
df["emotion"] = predict(df["transcript"].tolist(), settings, tokenizer, encoder, mlp, progress)
df["minute"] = (df["start_s"] / 60).round(2)
df["bin_5min"] = (df["start_s"] // 300).astype(int)
progress.empty()
st.success(f"Classified {len(df)} clips in {time.time() - start:.0f} seconds.")

# 1) table + download
st.subheader("Predicted emotion for every clip")
out = df[["start_s", "minute", "transcript", "emotion"]]
st.dataframe(out, width="stretch", height=300)
st.download_button("Download predictions as CSV", out.to_csv(index=False).encode("utf-8-sig"),
                   file_name="emotion_predictions.csv", mime="text/csv")

classes = settings["classes"]
colors = dict(zip(classes, plt.cm.tab20(np.linspace(0, 1, len(classes)))))

# 2) trend graph: share of each emotion per 5-minute bin
st.subheader("Emotion trends (share of each emotion per 5-minute bin)")
shares = pd.crosstab(df["bin_5min"], df["emotion"], normalize="index")
fig, ax = plt.subplots(figsize=(11, 4))
bottom = np.zeros(len(shares))
for emo in [c for c in classes if c in shares.columns]:
    ax.bar(shares.index * 5, shares[emo], width=4.5, bottom=bottom, color=colors[emo], label=emo, align="edge")
    bottom += shares[emo].values
ax.set_xlabel("minutes from start"); ax.set_ylabel("share of clips"); ax.set_ylim(0, 1)
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
st.pyplot(fig)

# 3) per-clip timeline
st.subheader("Per-clip emotion timeline")
fig, ax = plt.subplots(figsize=(11, 4))
rows = {c: i for i, c in enumerate(classes)}
ax.scatter(df["minute"], df["emotion"].map(rows), c=[colors[e] for e in df["emotion"]], s=25)
ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
ax.set_xlabel("minutes from start"); ax.grid(axis="x", alpha=0.3)
st.pyplot(fig)
