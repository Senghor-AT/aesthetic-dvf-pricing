#!/usr/bin/env python3
"""
Step 3 — Annotate façades with a binary aesthetic vector via GPT-4o-mini.

Usage:
    python 3_annotate.py --city-csv data/city/paris_20e_arrondissement_appartement.csv

Logic:
  • Reads the city CSV (from step 1).
  • For each UNIQUE address (image_name), looks up the image in `images/`.
  • Sends the image to OpenAI GPT-4o-mini with a structured prompt asking for
    a binary JSON vector of 30 aesthetic characteristics.
  • The SAME vector is copied to ALL transactions that share the same address.
  • The annotated CSV is saved to `data/annotated/`.
  • The script is IDEMPOTENT: rows that already have an annotation are skipped.

Plug/unplug features:
    Edit the FEATURES list below. Comment out / add any feature at will.
    The column names in the output CSV will match exactly.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import unicodedata
import random
from io import BytesIO
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("Run: pip install openai")

try:
    from config import OPENAI_KEY, IMAGES_FOLDER, ANNOTATED_FOLDER, MAX_OPENAI_ANNOTATIONS
except ImportError:
    OPENAI_KEY              = "YOUR_OPENAI_KEY_HERE"
    IMAGES_FOLDER           = "images"
    ANNOTATED_FOLDER        = "data/annotated"
    MAX_OPENAI_ANNOTATIONS  = None


# ==============================================================================
# ─── AESTHETIC FEATURES VECTOR ────────────────────────────────────────────────
# Plug / unplug by commenting/uncommenting any line.
# Each feature becomes a binary column (0/1) in the output CSV.
# ==============================================================================

FEATURES: list[str] = [
    # ── Façade materials ──────────────────────────────────────────────────────
    "brick_facade",          # Exposed brick or brick cladding
    "stone_facade",          # Cut or rough stone
    "concrete_facade",       # Raw or board-formed concrete
    "stucco_render",         # Smooth or textured render / plaster
    "wood_cladding",         # Wooden planks or shingles on façade
    "metal_cladding",        # Metal panels (zinc, aluminium, steel)
    "half_timbered",         # Colombages / half-timbered structure

    # ── Windows & openings ────────────────────────────────────────────────────
    "arched_windows",        # Round-arch or Gothic-arch windows
    "bow_window",            # Bay / bow window protruding from façade
    "dormer_window",         # Dormer / lucarne
    "decorative_window_frames",  # Ornate surrounds, pediments over windows

    # ── Ornamental elements ───────────────────────────────────────────────────
    "balcony",               # At least one balcony visible
    "wrought_iron_balcony",  # Balcony with wrought-iron railing
    "stone_balustrade",      # Stone balustrade / parapet
    "pilasters_or_columns",  # Engaged columns or pilasters
    "decorated_cornice",     # Ornate cornice at roof line
    "facade_moldings",       # Horizontal string courses or moldings
    "sculpted_elements",     # Bas-relief, keystones, mascaron, caryatids
    "frieze",                # Decorative band / frieze
    "wooden_sculpted_door",  # Ornate carved wooden front door

    # ── Colours ───────────────────────────────────────────────────────────────
    "yellow_facade",         # Predominantly yellow / ochre façade
    "blue_facade",           # Predominantly blue façade
    "green_facade",          # Predominantly green façade or shutters
    "red_facade",            # Predominantly red / terracotta façade
    "multicolor_facade",     # Multiple distinct façade colours

    # ── Vegetation & condition ────────────────────────────────────────────────
    "ivy_on_facade",         # Ivy or climbing plants covering façade
    "plants_on_balcony",     # Visible potted plants / flowers on balcony
    "vegetal_rooftop",       # Green roof or rooftop garden visible

    # ── Architectural style markers ───────────────────────────────────────────
    "curved_architecture",   # Curved / rounded façade form
    "facade_mural_or_art",   # Street art, mural or painted façade
]

# GPT-4o-mini pricing: $0.15 / 1M input tokens, $0.60 / 1M output tokens
INPUT_TOKEN_PRICE = 0.15 / 1_000_000
OUTPUT_TOKEN_PRICE = 0.60 / 1_000_000

# ==============================================================================
# OpenAI helpers
# ==============================================================================

_client: Optional["OpenAI"] = None


def _get_client() -> "OpenAI":
    global _client
    if _client is None:
        if OPENAI_KEY in ("", "YOUR_OPENAI_KEY_HERE"):
            raise EnvironmentError("OPENAI_KEY not set in config.py")
        _client = OpenAI(api_key=OPENAI_KEY)
    return _client


def _encode_image(path: str) -> str:
    """Resize to 600×600 (already the right size from step 2), base64-encode."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((600, 600), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_response(raw: str) -> Optional[dict[str, int]]:
    """Extract a JSON dict from the model reply. Returns None on failure."""
    raw = raw.strip()
    # Try direct JSON parse
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return {k: int(bool(v)) for k, v in data.items()}
    except json.JSONDecodeError:
        pass
    # Find JSON block in prose
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            if isinstance(data, dict):
                return {k: int(bool(v)) for k, v in data.items()}
        except json.JSONDecodeError:
            pass
    return None


def annotate_image(image_path: str, max_retries: int = 3) -> tuple[Optional[list[int]], float]:
    """
    Send the image to GPT-4o-mini. Returns (vector, cost) where vector is a list of
    0/1 values, one per feature in FEATURES, or None if the call fails.
    """
    client   = _get_client()
    try:
        b64  = _encode_image(image_path)
    except Exception as exc:
        print(f"    [Warning] Failed to encode image: {exc}", flush=True)
        return None, 0.0

    feat_str = ", ".join(FEATURES)

    prompt = (
        "You are an expert architectural analyst. "
        "Examine the street-view image of a building façade carefully. "
        "For each feature listed, output 1 if the feature is clearly visible, 0 otherwise. "
        "Return ONLY a JSON object with exactly these keys (no extra text):\n"
        f"{feat_str}"
    )

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text",      "text": prompt},
                            {"type": "image_url", "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                                "detail": "low",
                            }},
                        ],
                    }
                ],
                max_tokens=512,
                temperature=0.0,
            )
            content = resp.choices[0].message.content or ""
            parsed  = _parse_response(content)

            # Calculate cost
            cost = 0.0
            if hasattr(resp, "usage") and resp.usage:
                cost = (resp.usage.prompt_tokens * INPUT_TOKEN_PRICE) + (resp.usage.completion_tokens * OUTPUT_TOKEN_PRICE)

            if parsed is not None:
                return [parsed.get(f, 0) for f in FEATURES], cost
            print(f"    [Warning] Unparseable response (attempt {attempt}): {content[:120]}", flush=True)
        except Exception as exc:
            print(f"    [Warning] API error (attempt {attempt}): {exc}", flush=True)
        time.sleep(2 * attempt)

    return None, 0.0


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
        description="Step 3 — Annotate façades with a binary aesthetic vector."
    )
    parser.add_argument("--city-csv", required=True,
                        help="Path to the city CSV produced by step 1.")
    parser.add_argument("--force", action="store_true",
                        help="Re-annotate addresses that already have a vector.")
    parser.add_argument("--max", default=MAX_OPENAI_ANNOTATIONS,
                        help="Max API calls per run (can be count like '200', fraction like '0.10', or percentage like '10%').")
    args = parser.parse_args()

    os.makedirs(ANNOTATED_FOLDER, exist_ok=True)

    # ── Load city CSV ──────────────────────────────────────────────────────────
    df = pd.read_csv(args.city_csv)
    if df.empty:
        print("[Warning] City CSV is empty. Run step 1 first.", flush=True); return

    # ── Output path ────────────────────────────────────────────────────────────
    stem     = Path(args.city_csv).stem
    out_path = os.path.join(ANNOTATED_FOLDER, f"{stem}_annotated.csv")

    # ── Load or create annotated DataFrame ────────────────────────────────────
    if os.path.exists(out_path) and not args.force:
        df_ann = pd.read_csv(out_path)
        print(f"[Resume] Resuming from {out_path} ({len(df_ann):,} rows already)", flush=True)
    else:
        df_ann = df.copy()
        for feat in FEATURES:
            df_ann[feat] = pd.NA
        df_ann.to_csv(out_path, index=False)
        print(f"[Created] Created {out_path}", flush=True)

    # ── Identify unique addresses that still need annotation ──────────────────
    annotated_mask  = df_ann[FEATURES].notna().all(axis=1)
    pending_images  = df_ann.loc[~annotated_mask, "image_name"].unique().tolist()

    print(f"\n{'='*60}", flush=True)
    print(f" STEP 3 — AI Annotation  (GPT-4o-mini)", flush=True)
    print(f"  City CSV   : {args.city_csv}", flush=True)
    print(f"  Features   : {len(FEATURES)}", flush=True)
    print(f"  Total rows : {len(df_ann):,}", flush=True)
    print(f"  Annotated  : {annotated_mask.sum():,}", flush=True)
    print(f"  Pending    : {len(pending_images):,}", flush=True)
    print(f"{'='*60}\n", flush=True)

    if not pending_images:
        print("[Annotated] All rows already annotated.", flush=True)
        return

    # Parse limit and apply random sampling if limit < len(pending_images)
    limit = parse_sample_limit(args.max, len(pending_images))
    if limit < len(pending_images):
        print(f"[Warning] Safety limit applied: randomly sampling {limit} out of {len(pending_images)} pending items.", flush=True)
        random.seed(42)
        pending_images = random.sample(pending_images, limit)

    # ── Annotation loop ────────────────────────────────────────────────────────
    vector_cache: dict[str, list[int]] = {}
    done, failed = 0, 0
    total_cost = 0.0

    for i, img_name in enumerate(pending_images, 1):
        img_path = os.path.join(IMAGES_FOLDER, img_name)

        if not os.path.exists(img_path):
            print(f"  [{i}/{len(pending_images)}] [Warning] Image not found: {img_path}", flush=True)
            failed += 1
            continue

        cost = 0.0
        if img_name in vector_cache:
            vector = vector_cache[img_name]
        else:
            print(f"  [{i}/{len(pending_images)}] [AI] Annotating: {img_name}", flush=True)
            vector, cost = annotate_image(img_path)

        if vector is None:
            print(f"    [Failed] Annotation failed for {img_name}", flush=True)
            failed += 1
            continue

        vector_cache[img_name] = vector
        total_cost += cost

        # Apply vector to ALL rows with this image_name
        mask = df_ann["image_name"] == img_name
        df_ann.loc[mask, FEATURES] = vector

        # Save after every address (idempotent checkpoint)
        df_ann.to_csv(out_path, index=False)
        done += 1
        print(f"    [Done] Done ({mask.sum()} transactions updated) | Cost: ${cost:.6f} | Cumulative Cost: ${total_cost:.6f}", flush=True)

    print(f"\n[Annotation] Annotation session complete.", flush=True)
    print(f"   Annotated : {done}", flush=True)
    print(f"   Failed    : {failed}", flush=True)
    print(f"   Saved to  : {out_path}", flush=True)
    print(f"   Total Estimated Cost: ${total_cost:.4f}", flush=True)
    print(f"\n{'='*60}", flush=True)
    print(f" Next steps:", flush=True)
    print(f"   python 4_regression.py --annotated-csv {out_path}", flush=True)
    print(f"   python 5_xgboost.py    --annotated-csv {out_path}", flush=True)
    print(f"{'='*60}\n", flush=True)


if __name__ == "__main__":
    main()
