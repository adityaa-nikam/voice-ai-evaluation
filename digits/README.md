# From waveforms to ten digit classes

Can adapting one pretrained speech encoder block improve classification for two unseen speakers? This is a controlled classification task. It does not evaluate speech-to-text decoding or shopping intent.

## Audit the stored experiment
From this directory, run `python verify.py`. The script checks 3,000 unique source file hashes, class balance, speaker separation, all validation selections and all 6,000 test predictions. It rebuilds run/scores.csv and run/confusions.csv. The same 1,000 test clips appear in every run. Do not count repeated seeds as independent test examples.

## Retrain on CPU

Use a separate Python 3.12 environment on x86-64 Linux. A network connection is needed only for dependencies and fetch.py. Keep this environment separate from the faster-whisper experiment.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python fetch.py
    export WHISPER_DIR=inputs/whisper-tiny
    python train.py inputs/recordings reproduction
    python verify.py reproduction

The download script checks every WAV and model asset against the archived SHA-256 hashes. Results may vary across CPU builds. No external audio or base weights are embedded here. For a quick inference check after fetching, run

    python predict.py inputs/recordings/7_theo_0.wav

The default checkpoint contains only the tuned block, normalization and classifier for seed 17. Load a new one with CHECKPOINT=reproduction/checkpoint.pt. The program accepts mono PCM16 8 kHz WAVs. It always chooses one of ten digits, even for non-speech.

## Protocol

The split is custom, not FSDD's official split. The first three alphabetically sorted speakers (george, jackson, lucas) train the model. Nicolas is reserved for validation. Theo and Yweweler are held out for testing. Each speaker recorded 50 examples of each digit. File labels are supplied by FSDD. No second listener was recruited and upstream model pretraining overlap is unknown.

The loader linearly upsamples 8 kHz to 16 kHz. Whisper's feature extractor pads or truncates to 1.2 seconds (8 longer files). The shortened encoder uses 120 log-Mel frames and 60 positional embeddings. The two convolutions and first three blocks never update. Feature caches contain per-clip values only. No cross-split fitting occurs. The classifier averages the 60 output vectors, including padding, then uses a 384-to-10 linear projection. Both conditions use the same starting head and shuffle for each seed. The tuned arm also trains block four and the final layer normalization. Dropout is zero.

The objective is cross-entropy. AdamW uses 0.003 for the head and 0.00005 for updated encoder parameters, weight decay 0.01 and batch size 48. Six epochs run per arm and seed. The lowest validation loss determines the selected weights. All test rows, including errors, are preserved. The learning log contains mean batch-weighted training loss and end-of-epoch validation loss and accuracy.

## Sources and attribution

- [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), Zohar Jackson and contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The derived manifest and label tables retain this license. Added split, checksum and prediction fields. Original audio is retrieved separately.
- [OpenAI Whisper Tiny](https://huggingface.co/openai/whisper-tiny), multilingual encoder. See model-sha256.txt for exact upstream assets. The checkpoint contains a derived encoder block. See NOTICE.txt for upstream acknowledgment.
