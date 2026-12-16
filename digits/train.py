"""Speaker-disjoint English digit classification using a shortened Whisper encoder."""

from pathlib import Path
import wave, os, sys, csv, hashlib, copy
import numpy as np
import torch as t
from torch import nn
from transformers import WhisperModel, WhisperFeatureExtractor

t.set_num_threads(5)
t.manual_seed(17)
root = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
model = os.getenv("WHISPER_DIR", "openai/whisper-tiny")
enc = WhisperModel.from_pretrained(model).encoder.eval()
fe = WhisperFeatureExtractor.from_pretrained(model)
paths = sorted(root.glob("*.wav"))


def audio(p):
    with wave.open(str(p), "rb") as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (8000, 2, 1)
        x = (
            np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32)
            / 32768.0
        )
    return np.interp(np.arange(len(x) * 2) / 2, np.arange(len(x)), x).astype("float32")


def save(name, fields, rows):
    with open(out / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


splits = dict(
    george="train",
    jackson="train",
    lucas="train",
    nicolas="val",
    theo="test",
    yweweler="test",
)
people = [p.stem.split("_")[1] for p in paths]
labels = t.tensor([int(p.stem.split("_")[0]) for p in paths])
train, val, test = [
    t.tensor([i for i, n in enumerate(people) if splits[n] == s])
    for s in ("train", "val", "test")
]
assert [len(train), len(val), len(test)] == [1500, 500, 1000]
sha = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
assert len(set(sha)) == 3000
save(
    "manifest.csv",
    "file speaker label split sha256",
    [
        (p.name, n, int(y), splits[n], h)
        for p, n, y, h in zip(paths, people, labels, sha)
    ],
)


# Cache only the frozen prefix, with the original first 60 positional embeddings.
def block(layer, x):
    return layer(x, attention_mask=None, layer_head_mask=None)[0]


with t.no_grad():
    parts = []
    for j in range(0, len(paths), 48):
        mel = fe(
            [audio(p) for p in paths[j : j + 48]],
            sampling_rate=16000,
            max_length=19200,
            return_tensors="pt",
        ).input_features
        x = t.nn.functional.gelu(enc.conv1(mel))
        x = (
            t.nn.functional.gelu(enc.conv2(x)).transpose(1, 2)
            + enc.embed_positions.weight[:60]
        )
        for layer in enc.layers[:-1]:
            x = block(layer, x)
        parts.append(x)
        if j % 480 == 0:
            print("features", j, flush=True)
    X = t.cat(parts)
    del parts
    Z = t.cat([enc.layer_norm(block(enc.layers[-1], a)).mean(1) for a in X.split(48)])
print("features ready", flush=True)
history = []
predictions = []
for seed in (17, 29, 41):
    for mode in ("frozen", "tuned"):
        t.manual_seed(seed)
        head = nn.Linear(384, 10)
        last = copy.deepcopy(enc.layers[-1])
        norm = copy.deepcopy(enc.layer_norm)
        params = [dict(params=head.parameters(), lr=0.003)]
        if mode == "tuned":
            params.append(
                dict(
                    params=list(last.parameters()) + list(norm.parameters()), lr=0.00005
                )
            )
        opt = t.optim.AdamW(params, weight_decay=0.01)

        def forward(i):
            return head(Z[i] if mode == "frozen" else norm(block(last, X[i])).mean(1))

        @t.no_grad()
        def evaluate(ix):
            logits = t.cat([forward(i) for i in ix.split(48)])
            return logits.argmax(1), nn.functional.cross_entropy(
                logits, labels[ix]
            ).item()

        lowest = float("inf")
        for epoch in range(1, 7):
            loss_sum = 0.0
            for i in train[t.randperm(len(train))].split(48):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(forward(i), labels[i])
                loss.backward()
                opt.step()
                loss_sum += len(i) * loss.item()
            pred, vl = evaluate(val)
            acc = (pred == labels[val]).float().mean().item()
            history.append([seed, mode, epoch, loss_sum / len(train), vl, acc])
            if vl < lowest:
                lowest = vl
                best = epoch
                weights = copy.deepcopy([m.state_dict() for m in (head, last, norm)])
            print(seed, mode, epoch, round(vl, 4), round(acc, 3), flush=True)
        for m, state in zip((head, last, norm), weights):
            m.load_state_dict(state)
        if mode == "tuned" and seed == 17:
            t.save(
                dict(head=weights[0], last=weights[1], norm=weights[2]),
                out / "checkpoint.pt",
            )
        pred, _ = evaluate(test)
        for i, p in zip(test.tolist(), pred.tolist()):
            predictions.append(
                [seed, mode, best, paths[i].name, people[i], int(labels[i]), p]
            )
        save(
            "learning.csv", "seed mode epoch train_loss val_loss val_accuracy", history
        )
        save(
            "predictions.csv",
            "seed mode epoch file speaker truth prediction",
            predictions,
        )
