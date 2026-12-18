# Field recordings for the forest soundscape

The generator (`scripts/generate_forest_soundscape.py`) mixes any real
recordings you place here, listed in a `manifest.json` file. If there is no
manifest, the script runs exactly as before.

## 1. Get recordings

Good free sources:

| Source | Good for | Licence notes |
|---|---|---|
| [Xeno-canto](https://xeno-canto.org) | Bird songs and calls, by species | Mostly CC licences; check each file |
| [Macaulay Library (Cornell)](https://www.macaulaylibrary.org) | Birds, insects, frogs | Varies; often free for non-commercial use |
| [Freesound](https://freesound.org) | Stream, wind, rain, drips, creaks | Filter by CC0 for no-strings use |
| [BBC Sound Effects](https://sound-effects.bbcrewind.co.uk) | Forest, stream, wind ambience | Personal and research use only |

Check the licence before you publish or sell anything. CC0 and CC-BY are the
easiest to use commercially. Credit the author where the licence requires it.

## 2. Convert to a format the script reads

The script reads WAV, FLAC and OGG through `soundfile`. Use 16- or 24-bit WAV,
mono or stereo. Any sample rate is fine; the script resamples to 48 kHz. Files
that are 24-bit or mono, like most field recordings, work directly.

If you have an MP3, convert it with Audacity (File > Export) or ffmpeg:

    ffmpeg -i bird.mp3 -ac 1 field_recordings/bird.wav

## 3. Write `manifest.json`

Copy `manifest.example.json` to `manifest.json` and edit it. Each entry is one
recording placed on the timeline:

| Field | Meaning | Default |
|---|---|---|
| `file` | File name inside this folder | required |
| `start` | Start time in the clip, seconds | 0 |
| `duration` | Seconds of the source to use | whole file |
| `loop` | Repeat until the end of the clip | false |
| `gain_db` | Level relative to the file's peak (dBFS) | -12 |
| `pan` | -1 left, 0 centre, 1 right | 0 |
| `fade` | Fade in and out, seconds | 0.3 |
| `lowpass_hz` | Low-pass filter, for distant sounds | none |

Trim long recordings with `duration`, and keep the level low (around -12 to
-18 dBFS) so the field recordings blend with the generated layers.

## 4. Regenerate the clip

    /home/user/.audio-venv/bin/python scripts/generate_forest_soundscape.py audio/ancient_forest_30s.wav

The script prints how many recordings it mixed. The field recordings go
through the same reverb as the generated layers, so they sit in the same space.

## Notes

- Keep the recordings themselves out of Git if they're large. Add the folder
  to `.gitignore`, or use Git LFS, unless the licence allows redistribution.
- Recordings are mixed in mono and panned. Stereo files are summed to mono.
- To try a different folder without moving files, set `FIELD_RECORDINGS_DIR`.
