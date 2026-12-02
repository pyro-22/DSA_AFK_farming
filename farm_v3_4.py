"""
farm_v3_4.py — USER BUILD (ONNX, no PyTorch). Runs best.onnx through
onnxruntime directly, so it needs no torch/ultralytics install.
Behavior is identical to farm_v3_4_devbuild.py; only the detector differs
(see OnnxDetector below: letterbox -> onnxruntime -> decode boxes -> NMS).
Needs: pip install -r requirements.txt
best.onnx is exported at a FIXED 416x416 input; the size is read from the
model, so --imgsz does not exist here. Re-export to change it.

History: FULL UNATTENDED LOOP: no lock-on, fluid approach.

Changes from v3_3:
  * ROLLED BACK to PyTorch (best.pt). ONNX was ~1.65x faster in isolation but
    the gain was IRRELEVANT in-dungeon (the game itself eats the CPU headroom),
    and ONNX's fixed input size is an extra constraint — so .pt it is.
  * LOCK-ON REMOVED: no longer taps R3 when a worm is in range (testing without
    it). The lock-h / lock-cooldown args remain but are unused now.
  * FLUID APPROACH: the character now moves forward AND turns at the same time
    to center the worm (it already did, but the deadzone used to snap the turn
    to zero — now it eases off near center instead). While ATTACKING it keeps
    gently correcting aim instead of hard-freezing the camera (no more "stops
    to change the camera" stutter). No forward push while attacking so it
    doesn't overshoot.

Same as v3_3 otherwise:
  * Portal detector ignore-regions (cyan skill-HUD false-lock fix).
  * Discrete portal search: LOOK/TURN/WAIT x4 dirs -> RELOCATE, spotted -> go.

Also keeps the v3_1 change:
  * Regular RNG skills (RB/RT) fire ONLY while ATTACKING a worm.
  * Diamond skills (LB+X / LB+Y) still fire reactively on prompt.
  * Character swap (d-pad) rotates any time.

Joins everything that works:
  * v2.6 combat: debounced patterned search, lock-on, approach, attack,
    RNG skills (RB/RT, now attack-gated), RNG char swap (d-pad), reactive
    DIAMOND skills (edge-dominant detection -> LB+X / LB+Y).
  * quest_repeat chain: detect quest-complete -> press A -> find portal
    (camera-sweep search) -> approach portal -> retry (wait -> DPAD DOWN -> Y).
  * Loops forever: after retry, goes back to combat. First search after a
    restart walks forward LONGER to cross the starting ledge.

CONTROLS (global hotkeys; run terminal as ADMIN if unresponsive):
  F8 = toggle bot ON/OFF (starts OFF = manual)
  F7 = reset diamond stats ranges
  F9 = hard stop + quit

TEMPLATES (in ./png_helpers/):
  quest_complete.png   retry_dark.png

SETUP:
  pip install -r requirements.txt

BUTTON MAP: R3=lock-on, X=attack, RB/RT=RNG skills, DPAD=RNG swap,
            LB+X=Tempest, LB+Y=WindGrab, A=dismiss quest screen,
            DPAD-DOWN then Y = choose Retry.
"""

import argparse
import os
import random
import time

import cv2
import keyboard
import numpy as np
import onnxruntime as ort
import vgamepad as vg
from mss import mss

# ---- fixed regions (1920x1080 borderless) ----
QUEST_REGION = (590, 384, 1413, 467)
RETRY_REGION = (1240, 607, 1444, 651)
HELP_DIR = "png_helpers"

# Regions the PORTAL detector must IGNORE because they share the portal's cyan.
# (bottom-right skill HUD: Q/E icons are the same cyan as the portal)
PORTAL_IGNORE_REGIONS = [
    (1616, 946, 1917, 1056),   # bottom-right skill icons
]

# ---- diamond skill slots ----
DIAMONDS = [
    ("Tempest",  1167, 697, 1259, 785, "lb_x"),
    ("WindGrab", 1287, 695, 1372, 786, "lb_y"),
]


class OnnxDetector:
    """Minimal YOLO11 (Ultralytics-exported, no built-in NMS) runner.

    Model output is (1, 4 + num_classes, N): per candidate box cx, cy, w, h
    (in 416x416 input pixels) followed by class scores. We do the same steps
    Ultralytics does: letterbox in, confidence filter + NMS out, undo letterbox.
    """

    def __init__(self, path, conf=0.4, iou=0.7):
        if not os.path.exists(path):
            raise SystemExit(f"Missing model: {path}")
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])   # 416 for the shipped best.onnx
        self.conf = conf
        self.iou = iou

    def _letterbox(self, frame):
        h, w = frame.shape[:2]
        r = min(self.size / h, self.size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        pad_x, pad_y = (self.size - nw) / 2, (self.size - nh) / 2
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
        left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, r, left, top

    def detect(self, frame):
        """Return a list of (x1, y1, x2, y2) boxes in frame pixels."""
        img, r, left, top = self._letterbox(frame)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        blob = np.ascontiguousarray(blob, dtype=np.float32)[None] / 255.0
        out = self.sess.run(None, {self.input_name: blob})[0][0].T  # (N, 4+nc)
        scores = out[:, 4:].max(axis=1)
        keep = scores >= self.conf
        out, scores = out[keep], scores[keep]
        if len(out) == 0:
            return []
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1 = (cx - bw / 2 - left) / r
        y1 = (cy - bh / 2 - top) / r
        bw, bh = bw / r, bh / r
        rects = np.stack([x1, y1, bw, bh], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(rects, scores.tolist(), self.conf, self.iou)
        fh, fw = frame.shape[:2]
        boxes = []
        for i in np.array(idx).flatten():
            x, y, w, h = rects[i]
            boxes.append((max(0, int(x)), max(0, int(y)),
                          min(fw, int(x + w)), min(fh, int(y + h))))
        return boxes


def load_template(name):
    path = os.path.join(HELP_DIR, name)
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Missing template: {path}")
    return img


def match_in_region(frame, template, region, thresh):
    x1, y1, x2, y2 = region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or template.size == 0:
        return 0.0
    th, tw = template.shape[:2]
    ch, cw = crop.shape[:2]
    if th > ch or tw > cw:
        scale = min(ch / th, cw / tw)
        template = cv2.resize(template, (max(1, int(tw * scale)),
                                         max(1, int(th * scale))))
    res = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    return float(max_val)


def find_portal(frame, lo, hi, min_area, ignore_regions=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Blank out UI regions that share the portal's cyan (e.g. skill icons),
    # so the portal detector can't false-lock onto them.
    if ignore_regions:
        for (ix1, iy1, ix2, iy2) in ignore_regions:
            mask[iy1:iy2, ix1:ix2] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area <= best_area:
            continue
        best_area = area
        best = cv2.boundingRect(c)
    if best is None:
        return None
    x, y, w, h = best
    return x + w / 2, best_area, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="best.onnx")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--scale", type=float, default=0.5)
    # combat engagement
    p.add_argument("--range-h", type=int, default=250)
    p.add_argument("--lock-h", type=int, default=120)
    p.add_argument("--turn-gain", type=float, default=1.8)
    p.add_argument("--center-deadzone", type=float, default=0.06)
    p.add_argument("--forward-speed", type=float, default=0.8)
    p.add_argument("--attack-period", type=float, default=0.6)
    p.add_argument("--lock-cooldown", type=float, default=4.0)
    # combat search
    p.add_argument("--search-delay", type=float, default=1.8)
    p.add_argument("--search-fwd", type=float, default=0.8)
    p.add_argument("--search-turn", type=float, default=0.9)
    p.add_argument("--turn90-time", type=float, default=0.6)
    p.add_argument("--fwd-time", type=float, default=1.0)
    p.add_argument("--pause-time", type=float, default=0.5)
    # LONGER first-forward to cross the starting ledge after a restart
    p.add_argument("--ledge-fwd-time", type=float, default=5.0,
                   help="Seconds of forward walking at the START of a run (cross the ledge).")
    # RNG combos
    p.add_argument("--skill-period", type=float, default=1.0)
    p.add_argument("--swap-period", type=float, default=2.0)
    p.add_argument("--rng-jitter", type=float, default=0.6)
    # diamond detection (user-tuned defaults)
    p.add_argument("--diamond-thresh", type=float, default=0.10)
    p.add_argument("--diamond-cooldown", type=float, default=0.6)
    p.add_argument("--sat-min", type=int, default=50)
    p.add_argument("--val-min", type=int, default=50)
    p.add_argument("--w-viv", type=float, default=0.0)
    p.add_argument("--w-bri", type=float, default=0.1)
    p.add_argument("--w-edge", type=float, default=0.9)
    # quest complete / portal / retry
    p.add_argument("--match-thresh", type=float, default=0.75)
    p.add_argument("--quest-confirm", type=float, default=3.5,
                   help="Seconds quest-complete must persist (anti false-positive).")
    p.add_argument("--retry-confirm", type=float, default=3.0)
    p.add_argument("--cyan-lo", type=int, nargs=3, default=[85, 80, 150])
    p.add_argument("--cyan-hi", type=int, nargs=3, default=[105, 255, 255])
    p.add_argument("--portal-min-area", type=int, default=400)
    p.add_argument("--portal-search-turn", type=float, default=0.9,
                   help="Right-stick amount during the spin step.")
    # discrete portal-search timings
    p.add_argument("--ps-look", type=float, default=2.0,
                   help="Seconds looking ahead (still) at the start of a cycle.")
    p.add_argument("--ps-turn", type=float, default=0.8,
                   help="Seconds spinning (~90 degrees).")
    p.add_argument("--ps-wait", type=float, default=2.0,
                   help="Seconds waiting/settling after each turn to scan.")
    p.add_argument("--ps-dirs", type=int, default=4,
                   help="How many directions to scan before relocating.")
    p.add_argument("--ps-reloc", type=float, default=2.3,
                   help="Seconds walking a random direction to relocate.")
    p.add_argument("--ps-reloc-fwd", type=float, default=0.8,
                   help="Forward stick amount during relocate.")
    args = p.parse_args()

    w_total = max(1e-6, args.w_viv + args.w_bri + args.w_edge)

    print(f"Loading model: {args.model}")
    detector = OnnxDetector(args.model, conf=args.conf)
    quest_tpl = load_template("quest_complete.png")
    retry_tpl = load_template("retry_dark.png")

    gamepad = vg.VX360Gamepad()
    sct = mss()
    monitor = sct.monitors[args.monitor]
    screen_w = monitor["width"]
    lo = np.array(args.cyan_lo, dtype=np.uint8)
    hi = np.array(args.cyan_hi, dtype=np.uint8)

    # ---- top-level phase ----
    # COMBAT -> (quest complete) -> PORTAL_FIND -> PORTAL_APPROACH -> RETRY -> COMBAT...
    phase = "COMBAT"
    run_start = None          # for the ledge-crossing longer first forward
    just_restarted = True     # first run also crosses ledge

    bot_active = False
    fps_smooth = 0.0
    last_attack = last_lock = last_worm_seen = 0.0
    search_since = None
    next_skill = next_swap = 0.0
    f8_was = f7_was = False
    last_combo_msg = ""
    last_diamond_fire = {name: 0.0 for (name, *_) in DIAMONDS}
    quest_seen_since = None
    retry_seen_since = None

    # ---- portal search sub-state machine ----
    # steps: LOOK (still 2s) -> [TURN 1.4s -> WAIT 2s] x4 dirs -> RELOCATE 4.3s -> repeat
    ps_step = "LOOK"          # LOOK / TURN / WAIT / RELOCATE
    ps_step_since = None      # when the current step began
    ps_dirs_done = 0          # how many directions scanned this cycle
    ps_reloc_dir = 1.0        # random relocate stick direction (left/right +/-)

    def fresh_stats():
        return {name: {k: [1.0, 0.0] for k in ("VIV", "BRI", "EDGE", "CMB")}
                for (name, *_) in DIAMONDS}
    stats = fresh_stats()

    def build_pattern(first_fwd):
        f, t = args.search_fwd, args.search_turn
        first = first_fwd if first_fwd else args.fwd_time
        return [
            ("forward(ledge)", f, 0.0, first),
            ("turn right 90", 0.0,  t,  args.turn90_time),
            ("forward",       f, 0.0,  args.fwd_time),
            ("turn right 90", 0.0,  t,  args.turn90_time),
            ("forward",       f, 0.0,  args.fwd_time),
            ("pause",         0.0, 0.0, args.pause_time),
            ("forward",       f, 0.0,  args.fwd_time),
            ("turn left 90",  0.0, -t,  args.turn90_time),
        ]

    win = "Farm v3"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("\nReady. F8 = toggle, F7 = reset stats, F9 = quit. Starts OFF.\n")

    def neutral():
        gamepad.left_joystick_float(x_value_float=0.0, y_value_float=0.0)
        gamepad.right_joystick_float(x_value_float=0.0, y_value_float=0.0)
        gamepad.update()

    def tap(button, hold=0.06):
        gamepad.press_button(button=button)
        gamepad.update()
        time.sleep(hold)
        gamepad.release_button(button=button)
        gamepad.update()

    def pull_rt(hold=0.08):
        gamepad.right_trigger_float(value_float=1.0)
        gamepad.update()
        time.sleep(hold)
        gamepad.right_trigger_float(value_float=0.0)
        gamepad.update()

    def combo_lb(face, hold=0.06):
        gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
        gamepad.press_button(button=face)
        gamepad.update()
        time.sleep(hold)
        gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
        gamepad.release_button(button=face)
        gamepad.update()

    def set_sticks(ly, rx):
        gamepad.left_joystick_float(x_value_float=0.0, y_value_float=ly)
        gamepad.right_joystick_float(x_value_float=rx, y_value_float=0.0)
        gamepad.update()

    def sched(base):
        return time.time() + base + random.uniform(-args.rng_jitter, args.rng_jitter)

    def sig_vivid(r):
        if r.size == 0:
            return 0.0
        hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
        return float(np.logical_and(hsv[:, :, 1] > args.sat_min,
                                    hsv[:, :, 2] > args.val_min).mean())

    def sig_bright(r):
        if r.size == 0:
            return 0.0
        return float(cv2.cvtColor(r, cv2.COLOR_BGR2HSV)[:, :, 2].mean()) / 255.0

    def sig_edge(r):
        if r.size == 0:
            return 0.0
        return float((cv2.Canny(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), 50, 150) > 0).mean())

    def upd(slot, key, val):
        rng = stats[slot][key]
        rng[0] = min(rng[0], val)
        rng[1] = max(rng[1], val)

    try:
        while True:
            if keyboard.is_pressed("f9"):
                break
            f7 = keyboard.is_pressed("f7")
            if f7 and not f7_was:
                stats = fresh_stats()
                print("STATS RESET")
            f7_was = f7
            f8 = keyboard.is_pressed("f8")
            if f8 and not f8_was:
                bot_active = not bot_active
                print(f"BOT {'ACTIVE' if bot_active else 'OFF (manual)'}")
                if bot_active:
                    now = time.time()
                    next_skill = sched(args.skill_period)
                    next_swap = sched(args.swap_period)
                    last_worm_seen = now
                    phase = "COMBAT"
                    just_restarted = True
                    run_start = now
                    search_since = None
                else:
                    neutral()
                    search_since = None
            f8_was = f8

            t0 = now = time.time()
            frame = np.array(sct.grab(monitor))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            info = ""

            # ================= QUEST-COMPLETE CHECK (during combat) =================
            # Only meaningful while fighting; when confirmed, switch to portal phase.
            if phase == "COMBAT":
                q_score = match_in_region(frame, quest_tpl, QUEST_REGION,
                                          args.match_thresh)
                if q_score >= args.match_thresh:
                    if quest_seen_since is None:
                        quest_seen_since = now
                    if now - quest_seen_since >= args.quest_confirm:
                        if bot_active:
                            neutral()
                            tap(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)  # dismiss screen
                            print("  -> QUEST COMPLETE confirmed, pressed A")
                            time.sleep(1.0)
                        phase = "PORTAL_FIND"
                        quest_seen_since = None
                        ps_step, ps_step_since, ps_dirs_done = "LOOK", None, 0
                else:
                    quest_seen_since = None

            # ============================ PHASES ============================
            if phase == "COMBAT":
                # ---- diamond skills (fire-and-forget) ----
                for (name, dx1, dy1, dx2, dy2, kind) in DIAMONDS:
                    reg = frame[dy1:dy2, dx1:dx2]
                    viv, bri, edg = sig_vivid(reg), sig_bright(reg), sig_edge(reg)
                    cmb = (args.w_viv*viv + args.w_bri*bri + args.w_edge*edg) / w_total
                    upd(name, "VIV", viv); upd(name, "BRI", bri)
                    upd(name, "EDGE", edg); upd(name, "CMB", cmb)
                    col = (0, 255, 0) if cmb >= args.diamond_thresh else (255, 200, 0)
                    cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), col, 2)
                    if (bot_active and cmb >= args.diamond_thresh
                            and now - last_diamond_fire[name] >= args.diamond_cooldown):
                        combo_lb(vg.XUSB_BUTTON.XUSB_GAMEPAD_X if kind == "lb_x"
                                 else vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                        last_diamond_fire[name] = now
                        last_combo_msg = f"diamond {name}"

                # ---- YOLO worms ----
                in_attack = False   # true only while actually attacking a worm
                target, best_area = None, 0
                for (x1, y1, x2, y2) in detector.detect(frame):
                    a = (x2 - x1) * (y2 - y1)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 0), 1)
                    if a > best_area:
                        best_area, target = a, (x1, y1, x2, y2)

                if target is not None:
                    last_worm_seen = now
                    search_since = None
                    just_restarted = False   # we found worms, ledge is behind us
                    x1, y1, x2, y2 = target
                    box_h = y2 - y1
                    cx = (x1 + x2) / 2
                    offset = (cx - screen_w / 2) / (screen_w / 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                    # smooth proportional turn toward the worm (no hard deadzone
                    # snap-to-zero; small offsets -> small turns -> fluid tracking)
                    turn = max(-1.0, min(1.0, offset * args.turn_gain))
                    if abs(offset) <= args.center_deadzone:
                        turn *= 0.25   # ease off near center instead of cutting to 0

                    if box_h >= args.range_h:
                        info = "ATTACKING"
                        in_attack = True    # regular RB/RT skills allowed only here
                        if bot_active:
                            # keep gently correcting aim WHILE attacking (don't
                            # freeze the camera); no forward push so we don't
                            # overshoot the worm.
                            set_sticks(0.0, turn)
                            if now - last_attack >= args.attack_period:
                                tap(vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
                                last_attack = now
                    else:
                        info = "APPROACHING"
                        if bot_active:
                            # move forward AND turn at the same time -> fluid
                            set_sticks(args.forward_speed, turn)
                else:
                    if now - last_worm_seen < args.search_delay:
                        info = "WAITING"
                        if bot_active:
                            neutral()
                        search_since = None
                    else:
                        if search_since is None:
                            search_since = now
                            # build pattern; first forward is long if we just restarted
                            first_fwd = args.ledge_fwd_time if just_restarted else None
                            pattern = build_pattern(first_fwd)
                            pattern_total = sum(s[3] for s in pattern)
                        if bot_active:
                            elapsed = (now - search_since) % pattern_total
                            acc = 0.0
                            step_label = ""
                            for label, ly, rx, dur in pattern:
                                if elapsed < acc + dur:
                                    step_label = label
                                    set_sticks(ly, rx)
                                    break
                                acc += dur
                            info = f"SEARCH ({step_label})"

                # ---- RNG combos ----
                if bot_active:
                    # Regular skills (RB/RT) only fire while ATTACKING a worm,
                    # so they aren't wasted crossing the empty ledge / walking.
                    if in_attack and now >= next_skill:
                        if random.random() < 0.5:
                            tap(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
                        else:
                            pull_rt()
                        next_skill = sched(args.skill_period)
                    # Character swap still rotates any time (cooldowns / flow).
                    if now >= next_swap:
                        tap(random.choice([
                            vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP,
                            vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT,
                            vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN]))
                        next_swap = sched(args.swap_period)

            elif phase == "PORTAL_FIND":
                # --- IMMEDIATE INTERRUPT: portal spotted at ANY moment -> go ---
                res = find_portal(frame, lo, hi, args.portal_min_area, PORTAL_IGNORE_REGIONS)
                if res is not None:
                    _, area, (bx, by, bw, bh) = res
                    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (255, 255, 0), 3)
                    info = f"PORTAL SPOTTED area={area:.0f} -> go!"
                    if bot_active:
                        neutral()
                    # reset search sub-state for next time
                    ps_step, ps_step_since, ps_dirs_done = "LOOK", None, 0
                    phase = "PORTAL_APPROACH"
                else:
                    # --- discrete look/turn/wait/relocate search ---
                    if ps_step_since is None:
                        ps_step_since = now
                    el = now - ps_step_since

                    if ps_step == "LOOK":            # still, scan ahead
                        if bot_active:
                            neutral()
                        info = f"PORTAL_FIND: LOOK {el:.1f}/{args.ps_look:.1f}s"
                        if el >= args.ps_look:
                            ps_step, ps_step_since = "TURN", now
                            ps_dirs_done = 0

                    elif ps_step == "TURN":          # spin ~90 deg
                        if bot_active:
                            set_sticks(0.0, args.portal_search_turn)
                        info = f"PORTAL_FIND: TURN {el:.1f}/{args.ps_turn:.1f}s (dir {ps_dirs_done+1})"
                        if el >= args.ps_turn:
                            if bot_active:
                                neutral()
                            ps_step, ps_step_since = "WAIT", now

                    elif ps_step == "WAIT":          # settle + scan
                        if bot_active:
                            neutral()
                        info = f"PORTAL_FIND: WAIT {el:.1f}/{args.ps_wait:.1f}s (dir {ps_dirs_done+1})"
                        if el >= args.ps_wait:
                            ps_dirs_done += 1
                            if ps_dirs_done >= args.ps_dirs:
                                # scanned all directions -> relocate randomly
                                ps_reloc_dir = random.choice([-1.0, 1.0])
                                ps_step, ps_step_since = "RELOCATE", now
                            else:
                                ps_step, ps_step_since = "TURN", now

                    elif ps_step == "RELOCATE":      # walk a random direction
                        if bot_active:
                            # walk forward with a slight random turn bias
                            set_sticks(args.ps_reloc_fwd,
                                       ps_reloc_dir * args.portal_search_turn * 0.4)
                        info = f"PORTAL_FIND: RELOCATE {el:.1f}/{args.ps_reloc:.1f}s"
                        if el >= args.ps_reloc:
                            if bot_active:
                                neutral()
                            ps_step, ps_step_since, ps_dirs_done = "LOOK", now, 0


            elif phase == "PORTAL_APPROACH":
                r_score = match_in_region(frame, retry_tpl, RETRY_REGION,
                                          args.match_thresh)
                if r_score >= args.match_thresh:
                    if bot_active:
                        neutral()
                    phase = "RETRY"
                    retry_seen_since = now
                    info = "retry prompt detected"
                else:
                    res = find_portal(frame, lo, hi, args.portal_min_area, PORTAL_IGNORE_REGIONS)
                    if res is None:
                        info = "PORTAL lost, re-search"
                        phase = "PORTAL_FIND"
                        ps_step, ps_step_since, ps_dirs_done = "LOOK", None, 0
                    else:
                        cx, area, (bx, by, bw, bh) = res
                        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (255, 255, 0), 3)
                        offset = (cx - screen_w / 2) / (screen_w / 2)
                        if bot_active:
                            turn = 0.0 if abs(offset) <= args.center_deadzone \
                                else max(-1.0, min(1.0, offset * args.turn_gain))
                            set_sticks(args.forward_speed, turn)
                        info = f"PORTAL_APPROACH area={area:.0f}"

            elif phase == "RETRY":
                if bot_active:
                    neutral()
                score = match_in_region(frame, retry_tpl, RETRY_REGION,
                                        args.match_thresh)
                x1, y1, x2, y2 = RETRY_REGION
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                if score >= args.match_thresh:
                    if retry_seen_since is None:
                        retry_seen_since = now
                    held = now - retry_seen_since
                    info = f"RETRY prompt {score:.2f} held {held:.1f}s"
                    if held >= args.retry_confirm:
                        if bot_active:
                            tap(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN)  # Exit->Retry
                            time.sleep(0.3)
                            tap(vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)          # confirm = Y
                            print("  -> Retry chosen (down + Y). Restarting.")
                            time.sleep(2.0)  # let the restart/loading begin
                        # back to combat for the new run; cross the ledge again
                        phase = "COMBAT"
                        just_restarted = True
                        run_start = now
                        last_worm_seen = time.time()
                        search_since = None
                        retry_seen_since = None
                else:
                    retry_seen_since = None
                    info = f"RETRY waiting ({score:.2f})"

            # ---------------- overlay ----------------
            # show the portal ignore-regions (masked cyan) while portal-hunting
            if phase in ("PORTAL_FIND", "PORTAL_APPROACH"):
                for (ix1, iy1, ix2, iy2) in PORTAL_IGNORE_REGIONS:
                    cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (0, 0, 255), 1)
                    cv2.putText(frame, "ignore", (ix1, iy1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            dt = time.time() - t0
            fps = 1.0 / dt if dt > 0 else 0.0
            fps_smooth = fps if fps_smooth == 0 else (0.9*fps_smooth + 0.1*fps)
            mode = "ACTIVE" if bot_active else "MANUAL"
            color = (0, 0, 255) if bot_active else (0, 255, 255)
            cv2.putText(frame, f"[{mode}] {phase} | {info}  FPS {fps_smooth:4.1f}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"last combo: {last_combo_msg}", (20, 72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)
            cv2.putText(frame, "F8 toggle  F7 reset stats  F9 quit", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            if args.scale != 1.0:
                frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale)
            cv2.imshow(win, frame)
            cv2.waitKey(1)

    finally:
        neutral()
        cv2.destroyAllWindows()
        print("Stopped. Controls released.")


if __name__ == "__main__":
    main()