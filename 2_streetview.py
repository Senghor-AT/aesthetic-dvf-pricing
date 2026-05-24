#!/usr/bin/env python3
"""
Step 2 — Download Google Street View images (one per unique address).

Usage:
    python 2_streetview.py --city-csv data/city/paris_20e_arrondissement_appartement.csv

Logic:
  • Groups all transactions by image_name (= stable address key).
  • Downloads ONE image per unique address (pitch=20, no heading → Google
    auto-rotates to face the building façade).
  • Saves the image once; ALL transactions sharing the same address reference
    the same file (zero double downloads).
  • Skips addresses that already have an image in `images/`.
  • Images are saved as 600×600 JPEG.
"""

from __future__ import annotations

import argparse
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import random
from pathlib import Path
from typing import Optional

import pandas as pd

# ── Config ─────────────────────────────────────────────────────────────────────
try:
    from config import (
        GOOGLE_STREETVIEW_KEY,
        STREETVIEW_SIZE,
        STREETVIEW_PITCH,
        STREETVIEW_FOV,
        IMAGES_FOLDER,
        MAX_STREETVIEW_DOWNLOADS,
    )
except ImportError:
    GOOGLE_STREETVIEW_KEY     = "YOUR_GOOGLE_STREETVIEW_KEY_HERE"
    STREETVIEW_SIZE           = "600x600"
    STREETVIEW_PITCH          = 20
    STREETVIEW_FOV            = 90
    IMAGES_FOLDER             = "images"
    MAX_STREETVIEW_DOWNLOADS  = None

STREETVIEW_BASE_URL = "https://maps.googleapis.com/maps/api/streetview"
SLEEP_BETWEEN_CALLS = 0.2   # seconds — be polite to the API
STREETVIEW_PRICE_PER_REQ = 7.00 / 1000.0  # $0.007 per request


# ==============================================================================
# Helpers
# ==============================================================================

def normalize_for_path(value: str) -> str:
    """Turn any string into a safe filesystem filename."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9_\-\s]", "", text)
    text = re.sub(r"[\s\-]+", "_", text)
    return text.strip("_") or "unknown"


def image_name_to_api_address(image_name: str) -> str:
    """
    Convert the image_name key back to a human-readable address string
    that the Street View API can geocode.

    image_name format (produced by step 1):
        {code_postal}_{num_voie}_{type_voie}_{nom_voie}_{commune}.jpg
    Example:
        75020_32_rue_alexandre_dumas_paris.jpg
        →  "32 rue alexandre dumas paris 75020"
    """
    name = image_name.replace(".jpg", "")
    parts = name.split("_")
    if len(parts) < 4:
        return name.replace("_", " ")

    code_postal = parts[0]
    num_voie    = parts[1]
    type_voie   = parts[2]
    commune     = parts[-1]
    nom_voie    = " ".join(parts[3:-1])

    return f"{num_voie} {type_voie} {nom_voie} {commune} {code_postal}"


def download_one(address: str, out_path: str) -> bool:
    """
    Download a Street View image for `address` and save it to `out_path`.

    Parameters
    ----------
    address   : human-readable address string for the API
    out_path  : full filesystem path (ending in .jpg)

    Returns True on success, False otherwise.

    Street View parameters:
        size    = 600x600   (matches ResNet-50 input pipeline)
        pitch   = 20        (tilt up 20° → captures façade, not just road)
        heading = omitted   (Google auto-rotates to face the building)
        fov     = 90
    """
    encoded = urllib.parse.quote(address)
    url = (
        f"{STREETVIEW_BASE_URL}"
        f"?size={STREETVIEW_SIZE}"
        f"&location={encoded}"
        f"&pitch={STREETVIEW_PITCH}"
        f"&fov={STREETVIEW_FOV}"
        f"&key={GOOGLE_STREETVIEW_KEY}"
    )

    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            if resp.status != 200:
                print(f"  [Warning] HTTP {resp.status} for '{address}'", flush=True)
                return False
            data = resp.read()
            if not data:
                print(f"  [Warning] Empty response for '{address}'", flush=True)
                return False
            # Sanity check: Google returns a small grey image when no panorama
            # is available; it is typically < 5 KB.
            if len(data) < 5_000:
                print(f"  [Warning] Suspiciously small image ({len(data)} B) for '{address}' — skipping", flush=True)
                return False
            with open(out_path, "wb") as fh:
                fh.write(data)
            return True
    except Exception as exc:
        print(f"  [Warning] Error for '{address}': {exc}", flush=True)
        return False


def parse_sample_limit(val, total_len: int) -> int:
    """
    Parse the limit parameter which can be an integer, a fraction (0.10),
    or a percentage string ("10%"). Returns the integer count.
    """
    if val is None:
        return total_len
    val_str = str(val).strip().lower()
    if val_str in ("", "none"):
        return total_len
    if val_str.endswith("%"):
        try:
            pct = float(val_str.rstrip("%")) / 100.0
            return max(1, min(total_len, int(pct * total_len)))
        except ValueError:
            pass
    try:
        fval = float(val_str)
        if 0.0 < fval < 1.0:
            return max(1, min(total_len, int(fval * total_len)))
        else:
            return max(1, min(total_len, int(fval)))
    except ValueError:
        return total_len


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 2 — Download Street View images for unique addresses."
    )
    parser.add_argument("--city-csv", required=True,
                        help="Path to the city CSV produced by step 1.")
    parser.add_argument("--force", action="store_true",
                        help="Re-download images that already exist.")
    parser.add_argument("--max", default=MAX_STREETVIEW_DOWNLOADS,
                        help="Max downloads per run (can be count like '500', fraction like '0.10', or percentage like '10%').")
    args = parser.parse_args()

    if GOOGLE_STREETVIEW_KEY in ("", "YOUR_GOOGLE_STREETVIEW_KEY_HERE"):
        print("[Error] GOOGLE_STREETVIEW_KEY not set in config.py — aborting.", flush=True)
        return

    # ── Load data ──────────────────────────────────────────────────────────────
    df = pd.read_csv(args.city_csv)
    if df.empty:
        print("[Warning] CSV is empty. Run step 1 first.", flush=True)
        return

    os.makedirs(IMAGES_FOLDER, exist_ok=True)

    # ── Unique addresses ────────────────────────────────────────────────────────
    # image_name is the stable key. Drop .jpg for filesystem comparison.
    unique_images = df["image_name"].unique()
    print(f"\n{'='*60}", flush=True)
    print(f" STEP 2 — Street View download", flush=True)
    print(f"  CSV           : {args.city_csv}", flush=True)
    print(f"  Unique addrs  : {len(unique_images):,}", flush=True)
    print(f"  Images folder : {IMAGES_FOLDER}/", flush=True)
    print(f"  Pitch         : {STREETVIEW_PITCH}° (auto heading — Google faces the building)", flush=True)
    print(f"  Size          : {STREETVIEW_SIZE}", flush=True)
    print(f"{'='*60}\n", flush=True)

    # ── Check already downloaded ───────────────────────────────────────────────
    existing = {f for f in os.listdir(IMAGES_FOLDER) if f.endswith(".jpg")}
    todo     = [img for img in unique_images if img not in existing] if not args.force else list(unique_images)

    print(f"  Already downloaded : {len(existing):,}", flush=True)
    print(f"  To download        : {len(todo):,}", flush=True)

    if not todo:
        print("\n[OK] All images already present. Nothing to do.", flush=True)
        return

    # Parse limit and apply random sampling if limit < len(todo)
    limit = parse_sample_limit(args.max, len(todo))
    if limit < len(todo):
        print(f"\n[Warning] Safety limit applied: randomly sampling {limit} out of {len(todo)} items to process.", flush=True)
        random.seed(42)
        todo = random.sample(todo, limit)

    # ── Download loop ──────────────────────────────────────────────────────────
    downloaded, failed = 0, 0
    total_cost = 0.0
    for i, img_name in enumerate(todo, 1):
        out_path = os.path.join(IMAGES_FOLDER, img_name)
        address  = image_name_to_api_address(img_name)

        ok = download_one(address, out_path)
        if ok:
            downloaded += 1
            cost = STREETVIEW_PRICE_PER_REQ
            total_cost += cost
            print(f"  [{i}/{len(todo)}] [OK] {img_name} | Cost: ${cost:.3f} | Cumulative Cost: ${total_cost:.3f}", flush=True)
        else:
            failed += 1
            print(f"  [{i}/{len(todo)}] [Failed] {img_name} | Cost: $0.000 | Cumulative Cost: ${total_cost:.3f}", flush=True)

        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\nDone. Downloaded: {downloaded} | Failed: {failed} | Total Estimated Cost: ${total_cost:.2f}", flush=True)
    print(f"   Images folder: {os.path.abspath(IMAGES_FOLDER)}/", flush=True)
    print(f"\n{'='*60}", flush=True)
    print(f" Next step: python 3_annotate.py --city-csv {args.city_csv}", flush=True)
    print(f"{'='*60}\n", flush=True)


if __name__ == "__main__":
    main()
