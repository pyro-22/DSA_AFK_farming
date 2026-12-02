"""
pick_region.py — Find the pixel coordinates of a fixed on-screen spot.

Use this to "map" where a combo prompt (or any fixed UI element) appears.
It grabs one screenshot; you drag a box around the prompt; it prints the
coordinates AND saves the cropped image as a template you can match later.

WORKFLOW:
  1. Get the game to a state where the prompt is visible.
  2. Alt-tab and run this (it captures immediately, so have the prompt showing
     — OR pass --file to load a saved screenshot instead of live capture).
  3. Click-drag a tight box around the prompt in the window that opens.
  4. Press ENTER to confirm (or 'r' to redo, 'q' to cancel).
  5. It prints x1,y1,x2,y2 and saves crop.png.

SETUP:
    pip install opencv-python mss numpy

USAGE:
    python pick_region.py                     # live screen capture
    python pick_region.py --monitor 1
    python pick_region.py --file shot.png      # pick from a saved image
    python pick_region.py --out chain_prompt.png
"""

import argparse

import cv2
import numpy as np
from mss import mss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", default=None,
                   help="Load a saved screenshot instead of live capture.")
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--out", default="crop.png",
                   help="Filename to save the cropped template.")
    args = p.parse_args()

    if args.file:
        img = cv2.imread(args.file)
        if img is None:
            raise SystemExit(f"Could not load {args.file}")
    else:
        sct = mss()
        mon = sct.monitors[args.monitor]
        img = np.array(sct.grab(mon))
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    print("Drag a box around the prompt. ENTER=confirm, r=redo, q=quit.")

    # cv2's built-in ROI selector does the drag-box for us
    win = "Pick region  (drag box, ENTER to confirm)"
    r = cv2.selectROI(win, img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w, h = r
    if w == 0 or h == 0:
        print("No region selected. Nothing saved.")
        return

    x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
    crop = img[y1:y2, x1:x2]
    cv2.imwrite(args.out, crop)

    print("\n=== REGION ===")
    print(f"  x1, y1, x2, y2 = {x1}, {y1}, {x2}, {y2}")
    print(f"  width x height = {x2 - x1} x {y2 - y1}")
    print(f"  saved template -> {args.out}")
    print("\nUse this box as the region to watch, and this PNG as the template.")


if __name__ == "__main__":
    main()