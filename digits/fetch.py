"""Download only the public assets needed for the training replication."""

from pathlib import Path
from urllib.request import urlretrieve
import zipfile, hashlib, csv

base = Path("inputs")
base.mkdir(exist_ok=True)


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(str(path) + " differs from the recorded SHA-256")


rev = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
target = base / "fsdd.zip"
if not target.exists():
    urlretrieve(
        "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/" + rev,
        target,
    )
clips = base / "recordings"
clips.mkdir(exist_ok=True)
with zipfile.ZipFile(target) as z, open("run/manifest.csv") as f:
    for r in csv.DictReader(f):
        name = r["file"]
        assert Path(name).name == name
        path = clips / name
        path.write_bytes(
            z.read("free-spoken-digit-dataset-" + rev + "/recordings/" + name)
        )
        check(path, r["sha256"])
model = base / "whisper-tiny"
model.mkdir(exist_ok=True)
for line in Path("model-sha256.txt").read_text().splitlines():
    expected, name = line.split()
    path = model / name
    if not path.exists():
        urlretrieve(
            "https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/"
            + name,
            path,
        )
    check(path, expected)
print("All inputs match the experiment.")
