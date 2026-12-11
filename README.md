# FFT Lab

An interactive desktop app for learning how the **Fast Fourier Transform** works, built with
`pygame`, `numpy` and `opencv`. The FFT used throughout the app is implemented from scratch
(Cooley–Tukey) in [`core/fft-at-home/`](core/fft-at-home/), not borrowed from NumPy.

## Features

The app opens on a menu with five interactive pages:

| Page | What it does |
|---|---|
| **Fourier Epicycles** | Draws a photo's contours using rotating circles (Fourier vectors), with sliders to control the number of epicycles |
| **Audio noise removal** | Loads an MP3/WAV, shows the spectrum, and removes noise with a FFT low-pass filter — play the result back |
| **Cocktail party problem** | Separates a stereo mix into the original sources using ICA |
| **Image compression** | Compresses an image with a 2D FFT and a slider that controls how many frequencies are kept |
| **Convolution** | Compares direct 2D convolution vs. FFT convolution (the convolution theorem) side by side, with timings |

Press **Esc** or the **< Menu** button at any time to return to the menu.

## Installation

### Prerequisites

- **Python 3.10 or newer** (developed on 3.12) — [python.org](https://www.python.org/downloads/)
  On Windows, tick **"Add python.exe to PATH"** during the install.
- **git** (or you can just download the repository as a ZIP from GitHub)

### 1. Get the code

```bash
git clone https://github.com/Axetyy/FFT.git
cd FFT
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
> or use `cmd.exe` with `.venv\Scripts\activate.bat` instead.

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

This installs `numpy`, `opencv-python` and `pygame` (pygame ships prebuilt wheels, so no
extra SDL setup is needed).

### 4. Run it

```bash
python main.py
```

A 1100×750 window opens with the menu. `test_sound.mp3` in the project root is handy for
trying out the audio pages.

## Running the tests

Unit tests for the hand-written FFT and the signal-processing helpers use Python's `unittest`
framework. With [pytest](https://pytest.org) installed (`pip install pytest`):

```bash
python -m pytest tests
```

## Project structure

```
FFT/
├── main.py                  # App entry point (pygame window + page router)
├── core/
│   ├── fft-at-home/         # From-scratch Cooley–Tukey FFT / IFFT
│   ├── fft_at_home.py       # Wrappers: fft2, rfft2, irfft2, FFT convolution…
│   ├── fourier.py           # Fourier vectors / epicycles math
│   ├── contours.py          # Image → line contours (Canny + line joining)
│   ├── audio.py             # Denoising + ICA source separation
│   ├── image_compression.py # FFT-based image compression
│   ├── convolution.py       # Direct vs. FFT 2D convolution
│   └── explanations_complexity.md  # Why FFT convolution is O(M log M)
├── pages/                   # One file per interactive page
├── ui/                      # pygame helpers, sliders, audio playback, file dialog
├── tests/                   # Unit tests for the FFT and signal processing
└── main.ipynb               # Jupyter notebook exploring the same math
```

## Notes

- The Jupyter notebook (`main.ipynb`) is optional; open it with `jupyter lab` if you want to
  explore the math interactively.
