import wave, numpy as np


def read(key):
    with wave.open("audio/" + key + ".wav", "rb") as f:
        hz = f.getframerate()
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768.0
    return np.interp(np.arange(0, len(x), hz / 16000), np.arange(len(x)), x).astype(
        "float32"
    )


from faster_whisper import WhisperModel
import csv, time, sys, os
from pathlib import Path

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "rerun")
folder.mkdir(exist_ok=True)
for name in ["tiny", "base"]:
    model = WhisperModel(
        os.environ.get("MODEL_" + name.upper(), name),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
    )
    with open(folder / (name + ".csv"), "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "transcript", "wall_ms"])
        for r in csv.DictReader(open("manifest.csv", encoding="utf8")):
            t = time.perf_counter()
            seg, _ = model.transcribe(
                read(r["id"]),
                language=r["language"],
                beam_size=1,
                temperature=0,
                condition_on_previous_text=False,
                without_timestamps=True,
                max_new_tokens=64,
            )
            text = " ".join(s.text.strip() for s in seg)
            w.writerow([r["id"], text, round(1000 * (time.perf_counter() - t), 1)])
            f.flush()
