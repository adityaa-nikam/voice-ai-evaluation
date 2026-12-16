"""Reload the seed-17 classifier. Input is an FSDD-format 8 kHz mono PCM16 file."""

import sys, wave, os
import numpy as np
import torch as t
from transformers import WhisperModel, WhisperFeatureExtractor
from pathlib import Path

t.set_num_threads(4)
model = os.getenv("WHISPER_DIR", "openai/whisper-tiny")
e = WhisperModel.from_pretrained(model).encoder.eval()
fe = WhisperFeatureExtractor.from_pretrained(model)
state = t.load(
    os.getenv("CHECKPOINT", "run/checkpoint.pt"), weights_only=True, map_location="cpu"
)
e.layers[-1].load_state_dict(state["last"])
e.layer_norm.load_state_dict(state["norm"])
head = t.nn.Linear(384, 10)
head.load_state_dict(state["head"])


def read(path):
    with wave.open(path, "rb") as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (8000, 2, 1)
        x = (
            np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
            / 32768.0
        )
    return np.interp(np.arange(len(x) * 2) / 2, np.arange(len(x)), x).astype("float32")


with t.no_grad():
    for j in range(1, len(sys.argv), 48):
        names = sys.argv[j : j + 48]
        a = fe(
            [read(f) for f in names],
            sampling_rate=16000,
            max_length=19200,
            return_tensors="pt",
        ).input_features
        x = t.nn.functional.gelu(e.conv1(a))
        x = (
            t.nn.functional.gelu(e.conv2(x)).transpose(1, 2)
            + e.embed_positions.weight[:60]
        )
        for layer in e.layers:
            x = layer(x, attention_mask=None, layer_head_mask=None)[0]
        y = head(e.layer_norm(x).mean(1)).argmax(1)
        for f, v in zip(names, y.tolist()):
            print(Path(f).name, v)
