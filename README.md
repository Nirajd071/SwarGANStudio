<div align="center">

# SwarGAN Studio — Singing Voice Style Transfer

**Interactive Streamlit studio for non-parallel singing-voice style transfer, AI stem separation, acoustic feature analysis, and AutoVC model training.**

<p>
  <a href="https://nirajd071.github.io/projects/swargan-studio/"><img src="https://img.shields.io/badge/Portfolio-Case%20Study-10B981?style=for-the-badge&logo=githubpages&logoColor=white" alt="Portfolio Case Study" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-AutoVC-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch AutoVC" /></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-Studio%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
  <a href="https://librosa.org/"><img src="https://img.shields.io/badge/Librosa%20%2B%20PyWorld-DSP%20Pipeline-0A66C2?style=for-the-badge" alt="Librosa and PyWorld" /></a>
  <a href="https://github.com/facebookresearch/demucs"><img src="https://img.shields.io/badge/Demucs%20%2B%20yt--dlp-Stem%20Separation-6F42C1?style=for-the-badge" alt="Demucs" /></a>
</p>

<p>
  <a href="#preview">Studio Preview</a> •
  <a href="#highlights">Highlights</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#studio-workflow">Studio Workflow</a> •
  <a href="#deep-dive">Deep Dive</a>
</p>

</div>

> [!IMPORTANT]
> **Checkpoint &amp; Vocoder Notes:** No pretrained weights are shipped in `checkpoints/` (`AutoVC` initializes with random weights on startup unless `checkpoints/final_model.pth` exists). Train on your own vocal clips via the **Model Training** page or load a compatible AutoVC checkpoint before expecting realistic timbre transfer. Use the default **`griffin_lim`** (`SimpleVocoder`) option for audio synthesis — `NeuralVocoder` is an untrained architectural placeholder.

<a id="preview"></a>
<div align="center">
  <img src="screenshot.png" alt="SwarGAN Studio Streamlit Interface" width="880" />
</div>

<a id="highlights"></a>
## Highlights

<table>
  <tr>
    <td width="25%" valign="top">
      <b>Demucs Vocal Extraction</b><br /><br />
      Isolate clean vocals and accompaniment stems from uploaded audio (<code>WAV</code>, <code>MP3</code>, <code>FLAC</code>, <code>OGG</code>, <code>M4A</code>) or media URLs via <code>yt-dlp</code> + <code>ffmpeg</code> using <code>htdemucs</code>, <code>htdemucs_ft</code>, or <code>htdemucs_6s</code>.
    </td>
    <td width="25%" valign="top">
      <b>Content–Style Disentanglement</b><br /><br />
      Separates source melody and lyrics (32-dim BiLSTM bottleneck) from L2-normalized target singer timbre (8-dim speaker embedding) with <code>AutoVCLoss</code> code-consistency regularization.
    </td>
    <td width="25%" valign="top">
      <b>WORLD &amp; Librosa DSP</b><br /><br />
      Extracts 80-bin log mel-spectrograms (22.05 kHz), WORLD <code>DIO</code> + <code>StoneMask</code> F0 contours, <code>CheapTrick</code> spectral envelopes, and <code>D4C</code> aperiodicity with automated audio sanitization.
    </td>
    <td width="25%" valign="top">
      <b>In-Browser Training &amp; Analysis</b><br /><br />
      Upload clips to train <code>AutoVC</code> inside Streamlit, inspect training/validation loss curves, render mel-spectrogram and linear-Hz F0 plots, and download converted <code>.wav</code> outputs.
    </td>
  </tr>
</table>

<a id="architecture"></a>
## Pipeline &amp; Model Architecture

```mermaid
flowchart LR
    UrlOrFile["Upload Audio or Media URL"] -->|"yt-dlp + ffmpeg + Demucs"| Vocals["Isolated Vocals"]
    Vocals -->|"22.05 kHz Mono + Trim + LUFS Norm"| Prep["AudioProcessor and FeatureExtractor"]
    SrcAudio["Source Clip"] -->|"80-bin dB Mel-Spec"| ContentEnc["ContentEncoder - 3x Conv1d and BiLSTM"]
    TrgAudio["Target Style Clip"] -->|"80-bin dB Mel-Spec"| SpeakerEnc["SpeakerEncoder - Conv1d, BiLSTM, Mean Pool"]
    ContentEnc -->|"Content Code B x T x 32"| Concat["Time-Aligned Concatenation"]
    SpeakerEnc -->|"L2 Timbre Embed B x 8"| Concat
    Concat -->|"LSTM + Conv1d + BiLSTM"| Decoder["Decoder and 5-Layer Residual Postnet"]
    Decoder -->|"Converted Mel-Spec"| Vocoder["SimpleVocoder - 32-iter Griffin-Lim"]
    Decoder -->|"Re-encode for AutoVCLoss"| ContentEnc
    Vocoder --> OutWav["Synthesized Audio WAV"]
```

<a id="quick-start"></a>
## Quick Start

### 1. Prerequisites &amp; Installation

Requires **Python 3.11+** and **`ffmpeg`** on `PATH` (for `yt-dlp` audio extraction and `demucs` stem separation).

```bash
# Install ffmpeg (Debian/Ubuntu or macOS)
sudo apt-get install ffmpeg    # or: brew install ffmpeg

# Option A: Using uv (matches pyproject.toml and uv.lock)
uv sync

# Option B: Standard virtual environment + pip
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install numpy scipy librosa soundfile pyworld matplotlib streamlit requests demucs yt-dlp
```

### 2. Launch SwarGAN Studio

```bash
streamlit run app.py --server.port 5000
```

Open `http://localhost:5000` in your browser (configured in [.streamlit/config.toml](.streamlit/config.toml) with `headless = true` and `address = "0.0.0.0"`).

### 3. Generate Sample Test Tones &amp; Run Tests

```bash
# Optional: generate 1-second 440 Hz (/tmp/source.wav) and 330 Hz (/tmp/target.wav) test clips
python3 create_test_audio.py

# Run the unit and integration test suite
pip install pytest
python3 -m pytest tests/ -q
```

Control runtime log verbosity under the `swargan` namespace via:

```bash
export SWARGAN_LOG_LEVEL=DEBUG   # DEBUG, INFO (default), WARNING, ERROR
```

<a id="studio-workflow"></a>
## Studio Workflow (6 Interactive Pages)

| Sidebar Page | Purpose | Key Controls &amp; Outputs |
|---|---|---|
| **1. Voice Separation** | Extract vocals &amp; accompaniment stems from songs or URLs | File upload (`WAV`/`MP3`/`FLAC`/`OGG`/`M4A`) or URL (`YouTube`, `SoundCloud`, `Bandcamp`, `Vimeo`, `Dailymotion`, `Twitch`), Demucs model (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`), stem playback &amp; `.wav` download |
| **2. Audio Processing** | Load &amp; preprocess Source (melody/lyrics) and Target (timbre) clips | Resamples to `22050` Hz mono, validates against silence/NaNs/short clips, trims silence (`top_db=30`), normalizes loudness (`-23.0` LUFS), extracts mel + PyWorld features |
| **3. Model Training** | Fine-tune or load an `AutoVC` model in-session | Configures epochs (`1–200`), batch size (`1–8`, capped at `2` in UI loader), learning rate (`0.0001`), save interval, device (`auto`/`cpu`/`cuda`), plots loss curves, or loads `checkpoints/final_model.pth` |
| **4. Voice Conversion** | Synthesize converted singing voice | Uses uploaded target style (or falls back to source style reconstruction), runs `SimpleVocoder` (`griffin_lim`), plots original vs. converted waveforms, saves `audio_cache/converted_output.wav` |
| **5. Analysis &amp; Visualization** | Inspect acoustic features for source &amp; target audio | Plots Viridis dB mel-spectrograms and linear-Hz voiced F0 contours plus metrics (mel shape, F0 range, voiced ratio, frame count, mean F0, mean spectral level) |
| **6. Model Information** | Inspect parameter counts &amp; runtime environment | Displays loaded status, total/trainable parameters, PyTorch/CUDA hardware details, AutoVC flow diagram, and active constants from [config.py](config.py) |

<a id="deep-dive"></a>
## Technical Reference &amp; Deep Dive

<details>
<summary><b>1. AutoVC Architecture, Loss Objective &amp; Vocoder Details</b></summary>

- **Content Encoder ([models/autovc.py](models/autovc.py)):** 3-layer `ConvNorm` (`kernel_size=5`, `BatchNorm1d`, `ReLU`, `512` channels) followed by a 2-layer bidirectional `LSTM(512, 32)`; retains the forward direction `(B, T, 32)` as the bottleneck content representation.
- **Speaker Encoder ([models/autovc.py](models/autovc.py)):** 3-layer `ConvNorm` (`kernel_size=5`, `512` channels) followed by a 1-layer bidirectional `LSTM(512, 256)`, temporal average pooling across frames, linear projection to `STYLE_DIM = 8`, and L2 normalization (`F.normalize`).
- **Decoder &amp; Postnet ([models/autovc.py](models/autovc.py)):** Concatenates `(B, T, 32)` content with time-expanded `(B, T, 8)` speaker embedding, passes through `LSTM(40, 512, 1)`, 3x `ConvNorm(512, 512)` blocks, a 2-layer BiLSTM(`512, 512`), and `LinearNorm(1024, 80)`. A 5-layer `Postnet` predicts a residual refinement summed into `converted_postnet`.
- **Code-Consistency Training Objective (`AutoVCLoss`):** Computed as `lambda_rec * (MSE(converted, target) + MSE(converted_postnet, target)) + lambda_content * L1(content_recon, content)` with defaults `lambda_rec = 1.0` and `lambda_content = 1.0`. During `Trainer.train_epoch()` ([trainer.py](trainer.py)), `VoiceDataset` clips sequences to `15s` (`330,750` samples) and `200` mel frames and optimizes with `Adam` (`lr = 1e-4`), `StepLR(step_size=30, gamma=0.5)`, and gradient clipping (`max_norm = 1.0`).
- **Vocoders ([models/vocoder.py](models/vocoder.py)):** `SimpleVocoder` converts dB mel-spectrograms back to power (`10 ** (mel / 10)`), applies the pseudo-inverse mel filterbank, takes the square-root magnitude, and runs 32 iterations of PyTorch `stft`/`istft` Griffin-Lim phase reconstruction (`AudioProcessor` defaults to `"griffin_lim"`). `NeuralVocoder` provides an untrained `ConvTranspose1d` + 5-layer `Conv1d` demonstration stub.

</details>

<details>
<summary><b>2. DSP Constants &amp; Module Configuration</b></summary>

Values defined in [config.py](config.py) and [utils/audio_utils.py](utils/audio_utils.py):

| Category | Parameter | Value |
|---|---|---|
| **Audio &amp; STFT** | `SAMPLE_RATE` / `N_MELS` | `22050` Hz / `80` mel bins |
| **Windowing** | `N_FFT` / `WIN_LENGTH` / `HOP_LENGTH` | `1024` / `1024` / `256` samples |
| **Frequency Bounds** | `F_MIN` / `F_MAX` | `80` Hz / `8000` Hz |
| **Validation Guards** | `MIN_AUDIO_SAMPLES` / `SILENCE_RMS_THRESHOLD` | `1024` samples / `1e-5` RMS |
| **AutoVC Dimensions** | `CONTENT_DIM` / `STYLE_DIM` / `BOTTLENECK_DIM` / `HIDDEN_DIM` | `256` / `8` / `32` / `512` |
| **Trainer Defaults** | `BATCH_SIZE` / `LEARNING_RATE` / `NUM_EPOCHS` / `SAVE_INTERVAL` | `8` / `0.0001` / `100` / `10` |
| **Artifact Directories** | `MODEL_DIR` / `CHECKPOINT_DIR` / `AUDIO_CACHE_DIR` | `models` / `checkpoints` / `audio_cache` |

**Test Suite Coverage (`tests/`):**
- [tests/test_audio_utils.py](tests/test_audio_utils.py) — empty/silent/short clip rejection, stereo-to-mono downmix, NaN sanitization, loudness clipping guard, WAV roundtrip.
- [tests/test_feature_extractor.py](tests/test_feature_extractor.py) — mel-spectrogram shape, WORLD F0 pitch alignment on 220 Hz vibrato tone, multi-feature frame consistency, short-clip padding, normalization roundtrip.
- [tests/test_models.py](tests/test_models.py) — L2 speaker embeddings, bottleneck shapes, `AutoVC` forward shapes (with and without target), `AutoVCLoss` backward pass, `SimpleVocoder` / `NeuralVocoder` outputs.
- [tests/test_integration.py](tests/test_integration.py) — end-to-end audio → mel features → `AutoVC` → `SimpleVocoder` waveform synthesis.

</details>

<details>
<summary><b>3. Repository Structure</b></summary>

```text
SwarGANStudio/
├── app.py                           # 6-page Streamlit application entrypoint
├── audio_processor.py               # AudioProcessor orchestration, matplotlib plots & inference
├── config.py                        # Audio, AutoVC dimension, training & directory constants
├── trainer.py                       # VoiceDataset, Trainer loop, checkpoint save/load
├── create_test_audio.py             # Generates /tmp/source.wav (440 Hz) & /tmp/target.wav (330 Hz)
├── screenshot.png                   # Streamlit Audio Processing UI screenshot (1280x720)
├── pyproject.toml                   # Python >=3.11 dependencies & uv pytorch-cpu index sources
├── uv.lock                          # Locked dependency graph
├── .streamlit/
│   └── config.toml                  # Headless server (:5000) & coral/light theme
├── models/
│   ├── autovc.py                    # ContentEncoder, SpeakerEncoder, Decoder, Postnet, AutoVC, AutoVCLoss
│   └── vocoder.py                   # SimpleVocoder (32-iter Griffin-Lim) & NeuralVocoder placeholder
├── utils/
│   ├── audio_utils.py               # Validation, resampling, silence trim, RMS loudness norm, tensor helpers
│   ├── feature_extractor.py         # Librosa dB mel-specs & PyWorld DIO/StoneMask/CheapTrick/D4C
│   ├── vocal_separator.py           # yt-dlp URL extraction & Demucs CLI wrapper
│   └── logging_config.py            # SWARGAN_LOG_LEVEL-controlled swargan logger namespace
├── tests/
│   ├── conftest.py                  # Shared 220 Hz vibrato sine_audio fixture
│   ├── test_audio_utils.py
│   ├── test_feature_extractor.py
│   ├── test_models.py
│   └── test_integration.py
└── attached_assets/                 # Historical design prompt & troubleshooting notes
```

</details>
