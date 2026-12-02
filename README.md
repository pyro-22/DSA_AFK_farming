# Worm Farming Bot

An AFK farming bot for the cave dungeon in **DSA** (single-player, offline).
It plays the whole loop by itself, forever:

[![Showcase video: the bot farming the cave on its own](https://img.youtube.com/vi/Qr3Tu6P1-m4/maxresdefault.jpg)](https://youtu.be/Qr3Tu6P1-m4)

*Click the image to watch the showcase on YouTube.*


```
fight worms -> quest complete -> find the portal -> Retry -> fight worms ...
```

It only **looks at the screen** and **presses buttons on a virtual Xbox controller**.
It never reads or touches game memory.

> This is a hobby project, shared as-is. It works on my setup (1920x1080).
> It's not a polished app, and I don't plan to keep working on it.

---

## How it works

- **Eyes:** screen capture (`mss`).
  - Worms (brown on a brown cave) -> a small trained **YOLO11n** model (`best.onnx` / `best.pt`).
  - Everything else uses cheap OpenCV tricks, no training: image matching for the
    quest-complete banner and the Retry prompt (`png_helpers/`), a cyan color check
    for the portal, edge detection for the diamond skill prompts.
- **Brain:** a simple state machine: `COMBAT -> PORTAL_FIND -> PORTAL_APPROACH -> RETRY -> COMBAT`.
- **Hands:** a virtual Xbox 360 controller via `vgamepad` (the game ignores fake keyboard/mouse input).

A preview window shows what the bot sees (boxes, current phase, FPS).

---

## Requirements

- **Windows 10/11**
- **Python 3.10+** (tick "Add Python to PATH" when installing)
- **ViGEmBus driver**: needed for the virtual controller. `vgamepad` offers to install it
  the first time, or get it from the [ViGEmBus releases](https://github.com/nefarius/ViGEmBus/releases).
- The game at **1920x1080, borderless windowed** (not exclusive fullscreen).
  All screen regions are hardcoded for 1920x1080.

---

## Before you run it (read this)

### Your build matters
The bot can't carry a weak account. It plays simply: walk up, swing, use skills. You need a
**strong build for this farming spot: level 65+ recommended, with good gear.**
With a weak team it will take much longer, or lose.

### Recommended team
These are the characters the bot was tested with most, and the ones I recommend for this
farming method:

- Reina
- Eileen
- Theresia
- Charlotte
- Johnny
- Othello

Other characters may work, but they haven't been tested much.

### It's not perfect, and that's fine
The AI will sometimes fail: it can lock onto the wrong target, wander, or just mess things up
for a while. It usually recovers and finishes the run. This is meant to be **true AFK**:
start it and walk away. Don't watch what the AI is doing, or the magic will go away.

### Keep shadows ON
Don't turn shadows off in the graphics settings. The bot was built and tested with shadows
on, and without them the AI misbehaves. It can still finish the challenge, but it takes
longer, it can lose, and it might not find the portal.

### Resolution: tested on 1920x1080 only
The bot was tested on a 1920x1080 monitor, and its screen regions (banner, Retry prompt,
skill prompts, HUD mask) are hardcoded for that. If you play at a different resolution, you'll
need to adjust the setup yourself or ask an AI to help (see [Tuning](#tuning) below).

---

## Quick start (just run it)

1. Download this repo (green **Code** button -> **Download ZIP**) and unzip it.
2. Right-click **`run.bat`** -> **Run as administrator**.
   The first run creates a `venv` and installs the requirements (small, no PyTorch).
3. Open the game, enter the dungeon, and press **F8** to start the bot.

Administrator rights are needed so the F7/F8/F9 hotkeys work while the game has focus.

## Manual setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python farm_v3_4.py
```

## Controls

| Key | Action |
|-----|--------|
| **F8** | Turn the bot ON/OFF (it starts OFF) |
| **F7** | Reset the diamond-skill detection stats |
| **F9** | Stop and quit (releases the controller) |

---

## Two versions of the script

| File | For | Needs |
|------|-----|-------|
| `farm_v3_4.py` | **Users.** Runs `best.onnx` through onnxruntime. | `requirements.txt` (no PyTorch) |
| `farm_v3_4_devbuild.py` | **Developers.** Same bot, inference via Ultralytics, so you can load `best.pt` or your own retrained model. | `requirements-dev.txt` (pulls in PyTorch) |

Both behave the same; only the detector code differs.

---

## Tuning

Almost everything is a command-line flag. Run `python farm_v3_4.py --help` for all of them. Useful ones:

- `--monitor 2`: capture a different monitor (a grey/blank preview means the wrong monitor).
- `--conf 0.4`: worm detection confidence.
- `--range-h 250`: how tall a worm box must be before the bot stops walking and attacks.
- `--ledge-fwd-time 5`: how long to walk forward at the start of a run (to cross the ledge).
- `--cyan-lo / --cyan-hi`: portal color range, if the portal isn't detected.
- `--ps-look --ps-turn --ps-wait --ps-dirs --ps-reloc`: portal search timings.

**Different resolution or UI?** The fixed screen regions are constants at the top of the
script (`QUEST_REGION`, `RETRY_REGION`, `DIAMONDS`, `PORTAL_IGNORE_REGIONS`).
Use `pick_region.py` to draw a box on a screenshot: it prints the coordinates and saves a
cropped image, which you can use to replace the templates in `png_helpers/`.

---

## Retraining the model (devs)

The model is YOLO11n with one class (`worm_enemy`, which also covers the boss), trained
on about 220 labeled frames from one run. Train on a GPU (e.g. Google Colab):

```python
from ultralytics import YOLO
YOLO('yolo11n.pt').train(data='dataset/data.yaml', epochs=100, imgsz=640,
                         batch=16, patience=20)
```

Then export for the user build. `farm_v3_4.py` reads the input size from the model:

```python
YOLO('best.pt').export(format='onnx', imgsz=416, simplify=True)
```

The dataset isn't included (it's footage of the game). Record a run, extract frames,
and label the worms yourself (e.g. with LabelImg).

---

## License

AGPL-3.0 (see `LICENSE`), because the model was trained with
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.
