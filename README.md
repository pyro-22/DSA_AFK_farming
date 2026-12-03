# Worm Farming Bot

An AFK farming bot for the residual worm cleanup zone in **DragonSword: Awakening**.
It plays the whole loop by itself, forever:

```
fight worms -> quest complete -> find the portal -> Retry -> fight worms ...
```

*Click the image to watch the showcase on YouTube.*

[![Showcase video: the bot farming the cave on its own](https://img.youtube.com/vi/Qr3Tu6P1-m4/maxresdefault.jpg)](https://youtu.be/Qr3Tu6P1-m4)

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

## Minimum specs

**If you can run the game, the bot will most likely run too.** Everything runs on the
**CPU**: no graphics card setup, no CUDA, nothing extra. The worm detector is a tiny model
(about 10 MB). On my PC (Ryzen CPU, AMD RX 6650 XT) the bot runs at about 13 FPS while the
game is running, which is plenty for an AFK melee farm.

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

### Team benchmarks
Results from my own runs:

| Team | Wins | Win rate | Portal search misbehaved |
|------|------|----------|--------------------------|
| Reina, Charlotte, Johnny | 120 / 120 | 100% | 6 times |
| Eileen, Reina, Johnny | 74 / 80 | 92.5% | 3 times |
| Othello, Johnny, Theresia (no synergy) | 43 / 50 | 86% | never |

- **Othello, Cerese, Dana:** tested, and still doable, but the bot behaves weirdly with
  **ranged characters** (it's built to walk up and melee). The blue shades in ice effects or
  clothing can also confuse the portal search at the end of the run.
- **Castella, Lute, Ornette** and other "straightforward" characters can work fine.

### It's not perfect, and that's fine
The AI will sometimes fail: it can lock onto the wrong target, wander, or just mess things up
for a while. It usually recovers and finishes the run. This is meant to be **true AFK**:
start it and walk away. Don't watch what the AI is doing, or the magic will go away.

### Keep shadows ON
Don't turn shadows off in the graphics settings. The bot was built and tested with shadows
on, and without them the AI misbehaves. It can still finish the challenge, but it takes
longer, it can lose, and it might not find the portal.

I've managed to make the AI beat it cleanly in less than 2 minutes without shadows, but Reina's
sword triggered the portal detection because it's the same shade of blue. So red/green
colored characters can run with shadows on low; I just don't recommend it.

### Resolution: tested on 1920x1080 only
The bot was tested on a 1920x1080 monitor, and its screen regions (banner, Retry prompt,
skill prompts, HUD mask) are hardcoded for that. If you play at a different resolution, you'll
need to adjust the setup yourself or ask an AI to help (see [Tuning](#tuning) below).

---

## Quick start (just run it)

1. Download this repo (green **Code** button -> **Download ZIP**) and unzip it.
2. Right-click **`run.bat`** -> **Run as administrator**.
   The first run creates a `venv` and installs the requirements (small, no PyTorch).
3. Open the game and enter the dungeon.
4. **First run only:** drop down from the starting ledge yourself, **then** press **F8** to
   start the bot. From then on it handles every restart (including the ledge) on its own.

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

## Two versions of the script

| File | For | Model | Needs |
|------|-----|-------|-------|
| `farm_v3_4.py` | **End users** (just run it) | `best.onnx` via onnxruntime | `requirements.txt` (small, no PyTorch) |
| `farm_v3_4_devbuild.py` | **Developers** (change, retrain, experiment) | `best.pt` via Ultralytics + PyTorch | `requirements-dev.txt` (pulls in PyTorch) |

Both play exactly the same. Only the detector code differs:

- **The ONNX build is for end users.** It keeps the install small and the code
  self-contained (a ~40-line `OnnxDetector` class does what Ultralytics would do).
  `run.bat` uses this one.
- **The PyTorch build is for devs.** It uses Ultralytics, so it loads any YOLO model
  (`.pt` or `.onnx`), runs at any `--imgsz`, and can use an NVIDIA GPU. Use it while
  retraining or changing the model, then export to ONNX for the user build.

---

## For developers

### Using PyTorch instead of ONNX

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
python farm_v3_4_devbuild.py                      # uses best.pt by default
python farm_v3_4_devbuild.py --model my_model.pt  # your own model
python farm_v3_4_devbuild.py --imgsz 512          # any input size
```

PyTorch is a big install (hundreds of MB), which is why end users get the ONNX build.

### NVIDIA GPU (CUDA)

Everything defaults to CPU. If you have an NVIDIA card you can try running inference on it
with the dev build. This is **untested** (I'm on AMD), but Ultralytics supports it:

1. Install the CUDA build of PyTorch (pick your CUDA version on
   [pytorch.org](https://pytorch.org/get-started/locally/)), e.g.
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
2. Check it works: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.
3. Run with `--device 0` (first GPU):
   `python farm_v3_4_devbuild.py --device 0`

Note that the game itself also uses the GPU, so measure FPS with the game running.
Also try a bigger `--imgsz` (e.g. 640): more accurate on distant worms, and a GPU can afford it.

### Training your own model (`wormtraining.ipynb`)

The repo includes **`wormtraining.ipynb`**, the Google Colab notebook I used to train
`best.pt`. Colab gives you a free NVIDIA GPU, so you don't need one at home. You can use it
to improve the worm model, or to train a model for **other types of enemies** and plug it
into the bot.

The current model is YOLO11n with one class (`worm_enemy`, which also covers the boss),
trained on about 220 labeled frames from one run.

1. **Record and label.** Record a run (e.g. OBS at 1080p), extract frames, and draw boxes
   around the enemies (e.g. with LabelImg). Use the YOLO format: `images/train`,
   `images/val`, `labels/train`, `labels/val` and a `data.yaml`. Zip it as `dataset.zip`.
   The dataset isn't included here (it's footage of the game).
2. **Upload** `dataset.zip` to your Google Drive at `MyDrive/wormtraining/dataset.zip`
   (or change the paths in the notebook).
3. **Open the notebook in Colab**, set *Runtime -> Change runtime type -> GPU*, and run the
   cells. It fine-tunes `yolo11n.pt` and saves `best.pt` back to your Drive.
4. **Plug it in.**
   - Dev build: drop the new `best.pt` next to the script, or pass `--model path/to/model.pt`.
   - User build: export to ONNX first, then replace `best.onnx`.
     `farm_v3_4.py` reads the input size from the model:
     ```python
     from ultralytics import YOLO
     YOLO('best.pt').export(format='onnx', imgsz=416, simplify=True)
     ```

**Other enemies:** the bot attacks the biggest box of any class the model outputs, so a
model trained on a different enemy works as-is. If it has several classes, the bot treats
them all as targets. You'll likely want to re-tune `--range-h` (how tall a box is when the
enemy is in melee range) and `--conf`.

Tips from training this one: keep realistic noise in the frames (busy backgrounds, damage
numbers, HUD, partly hidden enemies), box only the visible part of the enemy, and never
box where a hidden enemy "should" be. If one case fails (e.g. distant enemies), add more
frames of that case rather than re-recording everything.

---

## License

AGPL-3.0 (see `LICENSE`), because the model was trained with
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.
