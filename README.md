# vinot — violin audio to MIDI

Model page with the same weights: [huggingface.co/vfdanil/vinot](https://huggingface.co/vfdanil/vinot)

vinot listens to a violin recording and writes it down as **sheet music** (PDF and MusicXML) and as **MIDI**. The MIDI keeps vibrato and intonation as pitch bend, so it holds the way the piece was played, not just which notes were in it.

What you get from one recording:

| Output | What it is | How |
|---|---|---|
| **Sheet music** | PDF to print and MusicXML to open in MuseScore / Sibelius / Finale. Tempo, meter, key and rhythm are estimated from the recording | `--sheet` |
| **MIDI** | every note with exact timing, vibrato and intonation as pitch bend | always |
| **CSV** | a plain table: onset, offset, MIDI pitch, cents | always |

No recording was ever annotated by hand to train this model. All the labels come from existing sheet music, automatic alignment, and the model labeling data for its next version.

- **On URMP, note F1 is 96.7.** The violin-specific model MUSC reports 93.0 and Google's MT3 reports 88.9.
- **Small:** about 5M parameters. It runs on a CPU, and 30 seconds of audio take a few seconds.
- **You can try it without code** in the Telegram bot [@vinotmidibot](https://t.me/vinotmidibot) (see [below](#the-telegram-bot-sheet-music-and-violin-covers)).

Author: Danil Varfolomeev ([Telegram](https://t.me/VF_danil), [channel](https://t.me/VF_Science2), [GitHub](https://github.com/danil202011)).

---

## Quick start

```bash
git clone https://github.com/danil202011/vinot
cd vinot
pip install -r requirements.txt
python vinot.py my_violin.mp3            # -> my_violin.mid and my_violin.csv
python vinot.py my_violin.mp3 --sheet    # + my_violin.musicxml, my_violin.pdf, my_violin.png
```

From Python:

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("vfdanil/vinot")
sys.path.insert(0, path)
from vinot import Vinot

model = Vinot.load(path)                 # device="cuda" if you have a GPU
notes = model.transcribe("my_violin.wav")
for n in notes[:5]:
    print(f"{n.onset:.2f}-{n.offset:.2f}s  midi {n.pitch}  {n.cents:+.0f} cents")
model.to_midi(notes, "out.mid")
model.to_sheet(notes, "my_violin.wav", "out", title="My piece")   # MusicXML + PDF
```

The output is a list of notes: `onset` and `offset` in seconds, `pitch` as a MIDI number, `cents` as the average deviation from the tempered pitch, and `cents_track` as the deviation every 10 ms. The MIDI file uses one channel per note in rotation, with a pitch bend range of ±2 semitones.

There are two decoding presets:
- `default` — the thresholds that gave the numbers below.
- `bot` — the slightly more sensitive settings the Telegram bot uses. It catches more quiet notes and adds a few more false ones.

---

## How it works

```
audio 16 kHz ─► VQT spectrogram ─► VQ-VAE encoder ─► 4 code streams ─► transcriber ─► notes + pitch bend
```

**1. Spectrogram.** VQT with 48 bins per octave and a 10 ms hop. It is stacked with its harmonics (HCQT, 5 channels) and runs alongside a log-mel spectrogram with spectral flux, which helps find note onsets.

**2. VQ-VAE with four separate streams.** Instead of one codebook for everything, the sound is split into parts, and each part has its own quantizer:

| Stream | What it carries | Quantizer | Rate |
|---|---|---|---|
| **P** | pitch | learned VQ codebook, 1224 codes | 10 ms |
| **R** | timbre, string, loudness | FSQ, levels 8·5·5·5 | 20 ms |
| **C** | deviation in cents (vibrato, intonation) | FSQ, 21 levels over ±50 cents | 20 ms |
| **T** | attack, start of a note | FSQ, levels 7·5 | 10 ms |

**Why not a single codebook?** One codebook mixes everything up: the same note played with a different timbre gets a different code, and the transcriber has to untangle that. Pitch has many distinct "shapes" in the spectrum, so it gets a learned VQ codebook. Dead codes are reset during training, and almost all 1224 codes are in use. Timbre, cents and attack already lie on a scale, so for them FSQ is enough. FSQ just rounds each number to a few levels: there is nothing to learn in the quantizer, codes cannot die, and training is more stable.

**3. Transcriber.** A small network made of 4 dilated convolution blocks and 2 local-attention layers (window 2.56 s). It only sees the quantized codes. It predicts five things for every 10 ms frame and each of 49 pitches (G3–G7): onset, exact onset position, "note is sounding", offset, and pitch at 1/5-semitone resolution, which becomes the pitch bend.

**4. Decoding.** Onsets are taken from peaks of the onset curve. Each note lasts while the "sounding" probability holds and no offset appears. A note is removed when the same note an octave away sounds at the same time and is much stronger.

---

## How it was trained without hand labels

1. **Notes already existed.** Training used recordings that come with sheet music: the MTG violin set (YouTube performances with notes, 34 h), the Bach Violin Dataset (6.5 h) and the violin part of MusicNet-EM (14.6 h). The catch is that sheet music does not match a performance in time: tempo, pauses and rubato differ for every player.
2. **Alignment and EM.** The notes were automatically aligned to the recording. A model was trained on that alignment, then re-labeled the same recordings more accurately, and the next model trained on the corrected labels. Every round the labels got cleaner.
3. **Noisy student.** The finished model labeled 653 YouTube solo-violin videos that have no sheet music at all. A new model was trained on those labels with a noisy input. This is the current version.
4. **Robustness.** Training used 553 real room impulse responses (reverb up to 4.5 s), 5.6 h of accompaniment (winds and piano) with a penalty for notes where only the accompaniment plays, and 4 h of synthetic pizzicato, because the real data had almost none.

Test sets (URMP and Bach10) and their pieces were kept out of training.

---

## Results

Note F1 in %, computed with `mir_eval`. "Onsets" means a note counts as correct when the pitch matches and the onset is within ±50 ms. "With offsets" also checks the note's end.

| Model | URMP, onsets | URMP, with offsets |
|---|---|---|
| **vinot** | **96.7** (P 97.6 / R 95.8) | 82.6 |
| MUSC (violin-specific, 2023) | 93.0 | **84.6** |
| MT3 (Google) | 88.9 | 82.2 |

The MUSC and MT3 numbers are taken from the MUSC paper. MT3 was trained on URMP itself.

**Where it is weaker:**
- **Note endings.** With offsets on URMP, MUSC is still a bit better (84.6 vs 82.6).
- **Bach10.** vinot gets 83.0 with onsets and 76.1 with offsets. The MUSC paper reports 77.0 on Bach10, but when we ran the released MUSC model ourselves we got 85.9, which is higher than vinot. So we don't claim a win on Bach10.

**Robustness benchmark (17 conditions):** URMP and Bach10 played through noise (white and pink, SNR 30/20/10 dB), synthetic and real reverb, MP3 64 kbps and phone AMR codecs, other tunings (A415, A442) and quiet input (−20 dB), plus ensembles. The score is the average of four numbers (URMP and Bach10, F1 with and without offsets), averaged over all 17 conditions:

| Model | Score |
|---|---|
| **vinot** (earlier version) | **0.790** |
| VioPTT | 0.733 |
| MUSC | 0.677 |
| YourMT3+ | 0.671 |

The benchmark is ours, and it has not been re-run on this exact version yet. vinot is not first everywhere: VioPTT handles long reverb better, and YourMT3+ is better on ensembles.

---

## The Telegram bot: sheet music and violin covers

[@vinotmidibot](https://t.me/vinotmidibot) has three modes:

- **Notes** — send a violin recording and get sheet music (PDF + MusicXML) and MIDI back. That is exactly this model plus the same sheet-music code that is in this repo.
- **Cover** — send any song and get it played on violin. The bot separates the track into parts (vocals, other instruments) and turns the melody into violin notes. Then it renders the violin and mixes it with the original backing, so you get "violin only", "violin + backing" and "violin + original".
- **Cover + notes** — the cover plus sheet music for it.

Covers use a **separate model**, which is not in this repo. It is the same architecture, fine-tuned to hear a melody in any instrument or voice and write it out for violin. This repo holds the model for transcribing real violin.

## Limitations

- Made for **violin**. Other instruments were not the target and were not evaluated. Violin covers of songs in the bot use a separate model.
- Pitch range is **G3–G7** (MIDI 55–103). Anything outside it is ignored.
- **Loud accompaniment** (piano, orchestra) lowers accuracy. For a mix, separate the violin first.
- **Very fast passages and repeated notes** of the same pitch sometimes merge into one note.
- Pizzicato was learned only from synthetic data, so expect it to be less reliable than bowed notes.

---

## License

**CC BY-NC 4.0** — free for research and personal use, not for commercial use. Part of the training data has restrictions of its own: the MTG/MUSC alignments are AGPL, and some audio comes from YouTube. Write to me if you want to use the model commercially.

## Thanks

- MTG (Music Technology Group, UPF) for the MUSC model, the aligned violin data and the alignment + EM idea: [github.com/MTG/violin-transcription](https://github.com/MTG/violin-transcription).
- Bach Violin Dataset (Zenodo 6050245), MusicNet-EM (Zenodo 7793342).
- FSQ: *Mentzer et al., "Finite Scalar Quantization: VQ-VAE Made Simple", 2023*.

---

## По-русски коротко

vinot переводит запись скрипки в ноты (PDF и MusicXML) и MIDI с pitch bend: вибрато и интонация сохраняются. Ни одна запись при обучении не размечалась вручную. Ноты брались из партитур, автоматически выравнивались по записям и уточнялись повторными проходами модели. Потом модель сама разметила 653 ролика с YouTube, и на этой разметке обучилась новая версия (noisy student).

Внутри VQ-VAE с четырьмя потоками. Высоту кодирует обучаемый кодбук на 1224 кода, а тембр, центы и атаку — FSQ. На URMP F1 по нотам 96.7: у MUSC 93.0, у MT3 88.9. Модель весит около 5M параметров и работает на CPU.

В боте [@vinotmidibot](https://t.me/vinotmidibot) три режима: «Ноты» (эта модель: PDF, MusicXML, MIDI), «Кавер» (любая песня на скрипке, отдельная модель, её здесь нет) и «Кавер + ноты». Вопросы пишите мне: [@VF_danil](https://t.me/VF_danil).
