# Evaluating Voice AI Agents
Aditya Nikam · Independent research · December 2026

Three independent experiments explore what a voice assistant hears, what its model learns and whether its replies agree with system records. The company studies use synthetic cases and evaluate recorded Gemini decisions. No production products or private calls were accessed.

[Read the research report](Aditya_Nikam_Evaluating_Voice_AI_Agents.pdf) · [Inspect transcripts](results/scored.csv) · [View historical scores](legacy_summary.csv)

## Can adapting one speech encoder block help with unfamiliar speakers?

I compared a linear classifier on frozen Whisper Tiny features with one that also updates the encoder’s final block and final normalization layer. Mean test accuracy increased by 3.2 percentage points on 1,000 isolated English digit recordings from two held-out speakers. Each seed uses the same split.

| Seed | Frozen | Tuned | Selected epochs, frozen / tuned |
| --- | ---: | ---: | ---: |
| 17 | 94.5% | 98.1% | 6 / 3 |
| 29 | 94.4% | 98.6% | 6 / 4 |
| 41 | 95.0% | 96.8% | 5 / 3 |

See [training instructions](digits/README.md), [learning curves](digits/run/learning.csv) and [saved predictions](digits/run/predictions.csv). Run `cd digits && python verify.py` in a separate shell for a no-download check. Data comes from the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) by Zohar Jackson and contributors, CC BY-SA 4.0. Only the classifier and updated encoder components for seed 17 are included. Pretrained weights and source recordings are downloaded separately. Isolated digits are far simpler than natural shopping requests.

## What changed when noise was added?

| Model | English clean | English noisy | Hindi both | Marathi both |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 8/10 | 1/10 | 0/20 | 0/20 |
| Base | 9/10 | 6/10 | 0/20 | 0/20 |

These are numeric matches under a limited parser. Five Tiny matches contain a conflicting pound symbol. Compare the en05_clean jacket example in [the transcripts](results/scored.csv) with [the reference](manifest.csv). The pound_flag field identifies that literal symbol only. This is an additional diagnostic selected after inspecting the results. It does not establish currency correctness. No conclusions about real callers or language quality should be drawn from these artificial voices.

## Verify without model downloads
From this directory with Python 3.12, run

    python score.py
    python -m unittest

Scoring requires only the standard library. The script checks 125 unique historical IDs and aggregates each study's saved scoring flags into legacy_summary.csv. It checks that the six baseline completion errors recur as revised progress errors. It does not independently rejudge semantic labels or call Gemini.

For the new run it scores the saved Tiny and Base transcripts in results/ and repeat/ against manifest.csv. See scored.csv for per-clip errors and summary.csv for totals in each directory. Wall time includes reading the WAV and decoding. Two runs overlapped on a shared host. Timings are diagnostic only.

## Repeat the audio experiment
Use a fresh Python 3.12 environment on Linux x86-64.

    python -m pip install -r requirements.txt
    python generate.py
    sha256sum -c audio-sha256.txt
    python transcribe.py rerun
    python score.py rerun

The first inference downloads Systran/faster-whisper-tiny and Systran/faster-whisper-base. For a pinned comparison, supply local directories via MODEL_TINY and MODEL_BASE, checking their four inference assets against model-sha256.txt. Revisions and hardware may change outputs. This repository distributes the generator and checksums for the 60 synthetic clips. Running generate.py creates the WAV files locally and rebuilds manifest.csv. Use a working copy. eSpeak NG voices en-us, hi and mr use rate 155 and default pitch. Each waveform has a clean copy and a seeded white Gaussian noise copy at 10 dB whole-clip SNR before clipping. The input is resampled by linear interpolation to 16 kHz. Decoding uses CPU INT8, 4 threads, the language code, beam 1, temperature 0, no initial prompt, no timestamps, no previous context and a 64-token cap. No model receives the script or expected amount.

## How to interpret the scores
WER = sum of token edit distances / total reference tokens. NFC, case folding, Devanagari digits and comma groups are normalised. Punctuation becomes spaces. Number words are not converted to digits for WER. WER can exceed 100% with insertions. The budget check separately maps listed English, Hindi and Marathi amount phrases and accepts exactly one recognised integer equal to the reference. This simple parser can miss variants and transliterations or pass a wrong currency, product or inequality. It was developed for this exploratory analysis, not a preregistered test. The scripts were newly authored and not used to fine-tune either model. Neither pretraining overlap nor listening quality was verified.

## Historical studies
Each folder in legacy/ contains original CSVs. The two Yellow files cover the same twelve IDs. Count Prompt_Improvement_Results only. Use Blind_Test where available. Remove expected fields from Bolna before a fresh attempt. Keep Answer_Key and Results outside inference inputs. Model version, full historical prompts, sampling settings and answer-key isolation cannot be recovered from these records. See prompts.md. Model outputs and references are untrusted data, not instructions.

## Attribution
The original case designs and saved study outputs came from Aditya Nikam's research archive. AI assistance supported synthetic audio creation, model training, inference, scoring code and report editing. The human speech study uses public corpus labels without a second listening review. The shopping experiment uses synthetic audio only. The fine-tuned classifier was never used for the shopping transcripts.
