#!/usr/bin/env python3
"""Procedurally synthesize a 30-second ancient-forest soundscape.

Layers (all generated from scratch, no samples):
  * wind through the canopy with gusts and leaf flutter
  * a distant forest stream with bubbles
  * dripping water onto leaves
  * insect hum and a branch creak
  * birds: thrush-like flute song, whistler trill, wren chirps,
    distant cuckoo, wood pigeon coos, woodpecker drumming
  * stereo placement, distance filtering and a large-space reverb

Output: 48 kHz / 24-bit / stereo WAV.

Usage:
    python scripts/generate_forest_soundscape.py [output.wav]
"""
import sys
import wave
from pathlib import Path

import numpy as np
from scipy import signal

SR = 48000
DUR = 30.0
N = int(SR * DUR)
rng = np.random.default_rng(20261218)
t = np.arange(N) / SR


# ---------------------------------------------------------------- helpers
def white(n):
    return rng.standard_normal(n)


def pink(n):
    x = np.fft.rfft(white(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    x = np.fft.irfft(x / np.sqrt(f), n)
    return x / np.max(np.abs(x))


def bandpass(x, lo, hi, order=4):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def lowpass(x, fc, order=4):
    sos = signal.butter(order, fc, btype="low", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def slow_noise(n, cutoff):
    """Smooth random curve in [0, 1] with roughly `cutoff` Hz bandwidth."""
    x = lowpass(white(n), cutoff, order=2)
    x = x / (np.max(np.abs(x)) + 1e-12)
    return 0.5 + 0.5 * x


def tone(dur, f0, f1, amp=1.0, harm=0.25, vib_hz=0.0, vib_depth=0.0,
         env="bird"):
    """Frequency-glide tone with optional vibrato and harmonics."""
    n = max(int(dur * SR), 4)
    tt = np.arange(n) / SR
    s = tt / dur
    s = s * s * (3 - 2 * s)  # smoothstep glide
    f = f0 + (f1 - f0) * s
    if vib_hz:
        f = f + vib_depth * np.sin(2 * np.pi * vib_hz * tt)
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = np.sin(ph) + harm * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
    if env == "exp":
        e = np.exp(-tt / (dur * 0.35))
    elif env == "swell":
        e = np.sin(np.pi * np.clip(s, 0, 1)) ** 0.6
    else:
        e = np.minimum(1, tt / 0.008) * np.minimum(1, (dur - tt) / 0.015)
    return sig * e * amp


class Mix:
    def __init__(self):
        self.buf = np.zeros((N, 2))

    def add(self, seg, start, pan=0.0, gain=1.0, fc=None):
        if fc:
            seg = lowpass(seg, fc, order=2)
        i = int(start * SR)
        if i >= N or i < 0:
            return
        L = min(len(seg), N - i)
        th = (pan + 1) * np.pi / 4
        self.buf[i:i + L, 0] += seg[:L] * gain * np.cos(th)
        self.buf[i:i + L, 1] += seg[:L] * gain * np.sin(th)

    def add_stereo(self, seg2, start, gain=1.0):
        i = int(start * SR)
        L = min(len(seg2), N - i)
        self.buf[i:i + L] += seg2[:L] * gain


def scale_note(note, k):
    start, dur, f0, f1 = note[:4]
    rest = note[4:]
    return (start * k[0], dur * k[1], f0 * k[2], f1 * k[2]) + rest


def render_phrase(notes, scale=(1, 1, 1)):
    """Return (buffer, length) for a list of (offset, dur, f0, f1, extras)."""
    length = 0.0
    parts = []
    for note in notes:
        start, dur, f0, f1 = note[:4]
        extra = note[4] if len(note) > 4 else {}
        start *= scale[0]
        dur *= scale[1]
        f0 *= scale[2]
        f1 *= scale[2]
        parts.append((start, tone(dur, f0, f1, **extra)))
        length = max(length, start + dur)
    out = np.zeros(int(length * SR) + 1)
    for start, seg in parts:
        i = int(start * SR)
        out[i:i + len(seg)] += seg
    return out


# ------------------------------------------------------------ environment
mix = Mix()

# Canopy wind: gusts modulate a broad, filtered pink-noise bed per channel.
gust = 0.3 + 0.7 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.061 * t
                                       + 1.4 * np.sin(2 * np.pi * 0.019 * t)))
for ch, pan in ((0, -0.35), (1, 0.35)):
    bed = lowpass(pink(N), 700) * gust * 0.55
    bed = bed * (0.8 + 0.2 * slow_noise(N, 0.3))
    mix.buf[:, ch] += bed

# Leaf flutter in the high canopy: 1-4 kHz noise, rapidly varying.
flutter = bandpass(white(N), 1100, 4200) * (gust ** 2)
flutter *= 0.3 + 0.7 * slow_noise(N, 7.0) ** 2
mix.buf[:, 0] += flutter * 0.10 * slow_noise(N, 0.2)
mix.buf[:, 1] += np.roll(flutter, 4000) * 0.10 * slow_noise(N, 0.2)

# Deep forest air: very low body.
body = lowpass(pink(N), 160) * 0.35
mix.buf[:, 0] += body
mix.buf[:, 1] += np.roll(body, 900)

# Distant stream on the left: noise bed plus random bubbles.
stream = bandpass(white(N), 500, 2600) * (0.4 + 0.6 * slow_noise(N, 0.5))
mix.buf[:, 0] += stream * 0.035
mix.buf[:, 1] += stream * 0.012
for _ in range(int(DUR * 22)):
    st = rng.uniform(0, DUR - 0.2)
    f = rng.uniform(320, 1100)
    seg = tone(rng.uniform(0.02, 0.05), f, f * rng.uniform(1.15, 1.45),
               amp=rng.uniform(0.02, 0.05), harm=0.0, env="exp")
    mix.add(seg, st, pan=rng.uniform(-0.9, -0.2), fc=3000)

# Drips falling onto leaves and into pools.
for _ in range(int(DUR * 0.7)):
    st = rng.uniform(0, DUR - 0.2)
    f = rng.uniform(1500, 2300)
    seg = tone(rng.uniform(0.04, 0.09), f, f * 0.45, amp=0.05, harm=0.3,
               env="exp")
    mix.add(seg, st, pan=rng.uniform(-0.8, 0.8), fc=5000)

# Insect hum: a high, pulsing shimmer that sits under everything.
insects = bandpass(white(N), 4200, 5600)
pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 26 * t) ** 2
insects *= pulse * 0.012 * (0.6 + 0.4 * slow_noise(N, 0.1))
mix.buf[:, 0] += insects
mix.buf[:, 1] += np.roll(insects, 1200)

# Old branch creaking, far to the right.
creak_start = 18.6
creak_len = 1.8
creak = tone(creak_len, 140, 205, amp=0.22, harm=0.7, env="swell")
creak *= 0.6 + 0.4 * np.sin(2 * np.pi * 9 * np.arange(len(creak)) / SR)
creak += 0.05 * white(len(creak)) * np.hanning(len(creak))
mix.add(lowpass(creak, 1600), creak_start, pan=0.75, gain=0.9)


# ------------------------------------------------------------------ birds
def thrush_song(start, pan, gain, fc, scale):
    notes = [
        (0.00, 0.34, 2300, 2950),
        (0.42, 0.22, 2950, 2450),
        (0.72, 0.55, 2500, 3350, {"amp": 0.9, "vib_hz": 9, "vib_depth": 70}),
        (1.38, 0.18, 3350, 3000),
        (1.60, 0.30, 3000, 3700),
        (1.98, 0.62, 2700, 2050, {"amp": 0.8, "vib_hz": 6, "vib_depth": 40}),
    ]
    seg = render_phrase(notes, scale=(1, 1, scale))
    mix.add(seg * 0.7, start, pan=pan, gain=gain, fc=fc)


def whistler_trill(start, pan, gain, fc):
    notes = []
    for k in range(14):
        base = 4300 if k % 2 == 0 else 5200
        notes.append((k * 0.065, 0.055, base, base * 1.12,
                      {"amp": 0.8, "harm": 0.15}))
    seg = render_phrase(notes)
    mix.add(seg, start, pan=pan, gain=gain, fc=fc)


def wren_chirps(start, pan, gain, fc):
    t0 = 0.0
    for _ in range(rng.integers(6, 10)):
        f = rng.uniform(6200, 7600)
        seg = tone(rng.uniform(0.05, 0.09), f, f * 1.2, amp=1.0, harm=0.1)
        mix.add(seg, start + t0, pan=pan + rng.uniform(-0.1, 0.1),
                gain=gain, fc=fc)
        t0 += rng.uniform(0.07, 0.13)


def cuckoo_call(start, pan, gain, fc):
    a = tone(0.42, 830, 800, amp=1.0, harm=0.45, vib_hz=5, vib_depth=6)
    b = tone(0.62, 630, 600, amp=0.85, harm=0.45, vib_hz=5, vib_depth=6)
    seg = np.zeros(int(1.3 * SR))
    seg[:len(a)] += a
    seg[int(0.62 * SR):int(0.62 * SR) + len(b)] += b
    mix.add(seg, start, pan=pan, gain=gain, fc=fc)


def wood_pigeon(start, pan, gain, fc):
    t0 = 0.0
    for _ in range(4):
        seg = tone(0.85, 390, 300, amp=1.0, harm=0.12, vib_hz=4,
                   vib_depth=8, env="swell")
        breath = bandpass(white(len(seg)), 300, 1200) * 0.08
        seg = seg + breath * np.sin(np.pi * np.arange(len(seg)) / len(seg))
        mix.add(seg, start + t0, pan=pan, gain=gain, fc=fc)
        t0 += 1.05


def woodpecker(start, pan, gain):
    t0 = 0.0
    for k in range(14):
        n = int(0.03 * SR)
        tt = np.arange(n) / SR
        click = white(n) * np.exp(-tt / 0.0025)
        click = lowpass(click, 6000, order=2)
        click += 0.6 * np.sin(2 * np.pi * 2350 * tt) * np.exp(-tt / 0.004)
        mix.add(click, start + t0, pan=pan, gain=gain)
        # Drumming speeds up, then trails off.
        t0 += 0.05 - 0.0025 * k if k < 8 else 0.035 + 0.012 * (k - 8)


# Place the birds across the 30 seconds with different distances/pans.
thrush_song(2.2, pan=-0.55, gain=0.55, fc=6500, scale=1.0)
thrush_song(12.8, pan=-0.45, gain=0.5, fc=6000, scale=0.93)
thrush_song(24.5, pan=-0.6, gain=0.5, fc=6200, scale=1.06)

whistler_trill(7.4, pan=0.25, gain=0.42, fc=7500)
whistler_trill(20.9, pan=0.1, gain=0.38, fc=7000)

wren_chirps(4.6, pan=0.6, gain=0.35, fc=9000)
wren_chirps(16.2, pan=-0.2, gain=0.3, fc=9000)
wren_chirps(27.4, pan=0.4, gain=0.32, fc=9000)

cuckoo_call(9.6, pan=0.85, gain=0.32, fc=2600)
cuckoo_call(22.8, pan=0.9, gain=0.28, fc=2400)

wood_pigeon(0.9, pan=-0.1, gain=0.22, fc=1400)
wood_pigeon(17.5, pan=0.2, gain=0.2, fc=1300)

woodpecker(14.6, pan=0.7, gain=0.45)
woodpecker(27.9, pan=-0.5, gain=0.32)

# ------------------------------------------------- field recordings (optional)
def load_field_recordings(mix):
    """Mix real recordings listed in <FIELD_DIR>/manifest.json, if present.

    Each manifest entry is an object with:
      file        WAV/FLAC/OGG file name inside FIELD_DIR (required)
      start       when it begins in the clip, seconds (default 0)
      duration    seconds of the source to use (default: whole file)
      loop        true to repeat the segment until the end of the clip
      gain_db     level relative to the peak, dBFS (default -12)
      pan         -1 (left) .. 1 (right) (default 0)
      fade        fade in/out length, seconds (default 0.3)
      lowpass_hz  optional low-pass, to push a sound into the distance
    Returns the number of recordings mixed.
    """
    import json
    import os

    field_dir = Path(os.environ.get("FIELD_RECORDINGS_DIR", FIELD_DIR))
    manifest = field_dir / "manifest.json"
    if not manifest.exists():
        return 0

    import soundfile as sf
    from math import gcd

    entries = json.loads(manifest.read_text())
    count = 0
    for e in entries:
        data, sr = sf.read(str(field_dir / e["file"]), dtype="float64",
                           always_2d=True)
        mono = data.mean(axis=1)
        if sr != SR:
            g = gcd(SR, sr)
            mono = signal.resample_poly(mono, SR // g, sr // g)

        if e.get("duration"):
            mono = mono[:int(e["duration"] * SR)]
        peak = np.max(np.abs(mono)) or 1.0
        mono = mono / peak * 10 ** (e.get("gain_db", -12) / 20)

        # Fade in and out so clip edges don't click.
        fade = int(min(e.get("fade", 0.3), len(mono) / SR / 2) * SR)
        if fade > 1:
            ramp = np.linspace(0, 1, fade)
            mono[:fade] *= ramp
            mono[-fade:] *= ramp[::-1]

        start = e.get("start", 0.0)
        if e.get("loop"):
            reps = int((DUR - start) * SR / len(mono)) + 1
            mono = np.tile(mono, reps)[:int((DUR - start) * SR)]

        mix.add(mono, start, pan=e.get("pan", 0.0),
                fc=e.get("lowpass_hz"))
        count += 1
    print(f"mixed {count} field recording(s) from {field_dir}")
    return count


FIELD_DIR = Path("field_recordings")
load_field_recordings(mix)

# ------------------------------------------------------------- reverb
ir_len = int(2.4 * SR)
ir_t = np.arange(ir_len) / SR
ir = np.stack([
    lowpass(white(ir_len), 5000) * np.exp(-ir_t / 0.5),
    lowpass(white(ir_len), 5000) * np.exp(-ir_t / 0.5),
], axis=1)
ir[0] = [1.0, 1.0]  # keep a little direct sound
ir /= np.sqrt(np.sum(ir ** 2))
wet = np.stack([
    signal.fftconvolve(mix.buf[:, c], ir[:, c])[:N] for c in range(2)
], axis=1)
out = mix.buf * 0.8 + wet * 0.22

# ------------------------------------------------------------ finishing
out -= np.mean(out, axis=0)
fade_in = np.minimum(1, t / 2.0)
fade_out = np.minimum(1, (DUR - t) / 3.0)
out *= (fade_in * fade_out)[:, None]

peak = np.max(np.abs(out))
out *= 10 ** (-1.0 / 20) / peak  # normalise to -1 dBFS

pcm = np.clip(np.round(out * (2 ** 23 - 1)), -(2 ** 23 - 1), 2 ** 23 - 1)
pcm = pcm.astype("<i4").reshape(-1)
raw = (pcm.view(np.uint8).reshape(-1, 4)[:, :3]).tobytes()

target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "audio/ancient_forest_30s.wav")
target.parent.mkdir(parents=True, exist_ok=True)
with wave.open(str(target), "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(3)
    wf.setframerate(SR)
    wf.writeframes(raw)

rms = np.sqrt(np.mean(out ** 2))
print(f"wrote {target} ({DUR:.1f}s, {SR} Hz, 24-bit stereo), "
      f"RMS {20 * np.log10(rms):.1f} dBFS")
