import ctypes as c, espeakng_loader as es, numpy as np, wave, csv
from pathlib import Path

Path("audio").mkdir(exist_ok=True)
lib = es.load_library()
hz = lib.espeak_Initialize(2, 0, str(Path(es.get_data_path()).parent).encode(), 0)
assert hz > 0
buf = []


@c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int, c.c_void_p)
def callback(ptr, n, _):
    if ptr and n:
        buf.append(c.string_at(ptr, 2 * n))
    return 0


lib.espeak_SetSynthCallback(callback)
lib.espeak_SetParameter(1, 155, 0)
rng = np.random.default_rng(17)
templates = {
    "en": (
        "en-us",
        "five hundred|one thousand|two thousand|three thousand|five thousand",
        "Show me {} under @ rupees|My budget for {} is @ rupees",
        "a backpack|running shoes|wireless headphones|a watch|a jacket|a phone case|a water bottle|a keyboard|a speaker|a travel bag",
    ),
    "hi": (
        "hi",
        "पाँच सौ|एक हजार|दो हजार|तीन हजार|पाँच हजार",
        "मुझे @ रुपये तक {} दिखाओ|{} के लिए मेरा बजट @ रुपये है",
        "एक बैग|जूते|हेडफोन|घड़ी|जैकेट|फोन कवर|पानी की बोतल|कीबोर्ड|स्पीकर|यात्रा का बैग",
    ),
    "mr": (
        "mr",
        "पाचशे|एक हजार|दोन हजार|तीन हजार|पाच हजार",
        "मला @ रुपयांपर्यंत {} दाखवा|{} घ्यायचे आहे माझे बजेट @ रुपये आहे",
        "एक बॅग|बूट|हेडफोन|घड्याळ|जॅकेट|फोन कव्हर|पाण्याची बाटली|कीबोर्ड|स्पीकर|प्रवासाची बॅग",
    ),
}
with open("manifest.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["id", "language", "condition", "reference", "budget", "seconds"])
    for lang, (voice, nums, frames, products) in templates.items():
        assert lib.espeak_SetVoiceByName(voice.encode()) == 0
        for i, prod in enumerate(products.split("|")):
            ref = (
                frames.split("|")[i // 5]
                .format(prod)
                .replace("@", nums.split("|")[i % 5])
            )
            buf.clear()
            b = ref.encode()
            assert lib.espeak_Synth(b, len(b) + 1, 0, 1, 0, 1, None, None) == 0
            lib.espeak_Synchronize()
            x = np.frombuffer(b"".join(buf), "<i2").astype(float)
            assert len(x) > hz and x.std() > 0
            noise = rng.normal(size=len(x))
            noise *= np.linalg.norm(x) / np.linalg.norm(noise) / 10 ** (10 / 20)
            for cond, y in [("clean", x), ("noise", x + noise)]:
                key = f"{lang}{i + 1:02}_{cond}"
                with wave.open("audio/" + key + ".wav", "wb") as a:
                    a.setparams((1, 2, hz, 0, "NONE", ""))
                    a.writeframes(np.clip(y, -32768, 32767).astype("<i2").tobytes())
                w.writerow(
                    [
                        key,
                        lang,
                        cond,
                        ref,
                        [500, 1000, 2000, 3000, 5000][i % 5],
                        round(len(x) / hz, 3),
                    ]
                )
