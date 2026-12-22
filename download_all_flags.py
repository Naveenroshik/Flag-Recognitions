#!/usr/bin/env python3
"""Download clean country flag PNGs from FlagCDN into raw_flags/.

Fetches https://flagcdn.com/en/codes.json, filters out sub-regional codes
(e.g., us-*, gb-*) and supranational organizations (eu, un), downloads each
flag PNG from https://flagcdn.com/w640/{code}.png with polite retries and
delay, verifies every file is a valid PNG, and prints a summary report.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

CODES_URL = "https://flagcdn.com/en/codes.json"
FLAG_URL_TEMPLATE = "https://flagcdn.com/w{width}/{code}.png"
NON_COUNTRY_CODES = {"eu", "un"}
HEADERS = {"User-Agent": "FlagRecognizerDownloader/1.0 (https://flagcdn.com)"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download clean country flag PNG images from FlagCDN into raw_flags/."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("raw_flags"),
        help="Destination folder for downloaded PNG flags (default: raw_flags).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        choices=(20, 40, 80, 160, 320, 640, 1280, 2560),
        help="FlagCDN PNG width in pixels (default: 640).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Polite delay in seconds between requests (default: 0.1).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Maximum download attempts per flag on transient errors (default: 3).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP request timeout in seconds (default: 20.0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download flags even if a valid PNG with the same name already exists.",
    )
    parser.add_argument(
        "--include-orgs",
        action="store_true",
        help="Include supranational codes like eu and un.",
    )
    return parser.parse_args()


def sanitize_filename(country_name: str, code: str) -> str:
    """Convert a country name to a safe Windows/cross-platform filename stem."""
    # Normalize accents (e.g., "Côte d'Ivoire" -> "Cote d'Ivoire") for safe paths.
    normalized = unicodedata.normalize("NFKD", country_name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    # Remove apostrophes and invalid filename characters.
    cleaned = ascii_name.replace("'", "").replace('"', "")
    cleaned = re.sub(r'[<>:/\\|?*().,&]+', " ", cleaned)
    # Collapse whitespace into underscores.
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
    return cleaned or code.lower()


def is_valid_png_bytes(data: bytes) -> tuple[bool, str]:
    """Verify bytes represent a valid, readable PNG image."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format != "PNG":
                return False, f"unexpected format: {img.format}"
            w, h = img.size
            if w <= 0 or h <= 0:
                return False, f"invalid dimensions: {w}x{h}"
            img.verify()
        # Re-open and decode pixels to catch truncated image streams.
        with Image.open(io.BytesIO(data)) as img:
            img.load()
        return True, f"{w}x{h}"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def is_valid_png_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    ok, _ = is_valid_png_bytes(path.read_bytes())
    return ok


def fetch_bytes(
    url: str,
    timeout: float,
    retries: int,
) -> bytes:
    """Fetch URL bytes with retries and exponential backoff on transient failures."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(retry_after) if retry_after and retry_after.isdigit() else (1.5 ** attempt)
                time.sleep(min(wait, 15.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.5 ** attempt)
                continue
            raise
    assert last_error is not None
    raise last_error


def filter_countries(
    codes_map: dict[str, str],
    include_orgs: bool,
) -> tuple[list[tuple[str, str]], int, int]:
    """Filter FlagCDN codes dict to sovereign/country-level 2-letter codes."""
    selected: list[tuple[str, str]] = []
    skipped_subregional = 0
    skipped_orgs = 0

    for raw_code, name in sorted(codes_map.items(), key=lambda kv: kv[1].lower()):
        code = raw_code.strip().lower()
        if "-" in code or len(code) != 2 or not code.isalpha():
            skipped_subregional += 1
            continue
        if not include_orgs and code in NON_COUNTRY_CODES:
            skipped_orgs += 1
            continue
        selected.append((code, name.strip()))

    return selected, skipped_subregional, skipped_orgs


def main() -> int:
    args = parse_args()
    start_time = time.perf_counter()

    print(f"Fetching country list from {CODES_URL} ...")
    try:
        raw_codes = fetch_bytes(CODES_URL, timeout=args.timeout, retries=args.retries)
        codes_map: dict[str, str] = json.loads(raw_codes.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"Error: Failed to fetch or parse {CODES_URL}: {exc}", file=sys.stderr)
        return 1

    countries, skipped_subregional, skipped_orgs = filter_countries(
        codes_map, include_orgs=args.include_orgs
    )
    print(
        f"Total entries in codes.json: {len(codes_map)} | "
        f"Selected: {len(countries)} | "
        f"Skipped sub-regional: {skipped_subregional} | "
        f"Skipped orgs (eu/un): {skipped_orgs}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve filenames cleanly while guarding against sanitized-name collisions.
    used_names: dict[str, str] = {}
    downloaded = 0
    skipped_existing = 0
    failures: list[tuple[str, str, str]] = []

    for idx, (code, name) in enumerate(countries, start=1):
        stem = sanitize_filename(name, code)
        if stem.lower() in used_names:
            stem = f"{stem}_{code}"
        used_names[stem.lower()] = code
        dest = args.out_dir / f"{stem}.png"

        if not args.overwrite and is_valid_png_file(dest):
            skipped_existing += 1
            continue

        url = FLAG_URL_TEMPLATE.format(width=args.width, code=code)
        try:
            data = fetch_bytes(url, timeout=args.timeout, retries=args.retries)
            ok, info = is_valid_png_bytes(data)
            if not ok:
                failures.append((code, name, f"invalid PNG ({info})"))
                print(f"  [{idx:3d}/{len(countries)}] FAIL  {code:<4} {name} -> invalid PNG ({info})")
                continue

            tmp_path = dest.with_suffix(".png.tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(dest)
            downloaded += 1
            if idx % 25 == 0 or idx == len(countries) or idx <= 5:
                print(f"  [{idx:3d}/{len(countries)}] OK    {dest.name:<38} ({info}, {len(data)} B)")
        except Exception as exc:  # noqa: BLE001
            failures.append((code, name, str(exc)))
            print(f"  [{idx:3d}/{len(countries)}] FAIL  {code:<4} {name} -> {exc}")

        if args.delay > 0 and idx < len(countries):
            time.sleep(args.delay)

    elapsed = time.perf_counter() - start_time
    print("\n=== Download Summary ===")
    print(f"Output directory:  {args.out_dir}")
    print(f"Downloaded:        {downloaded}")
    print(f"Skipped existing:  {skipped_existing}")
    print(f"Failed:            {len(failures)}")
    print(f"Elapsed time:      {elapsed:.1f}s")

    if failures:
        print("\nFailures:")
        for code, name, err in failures:
            print(f"  - {code} ({name}): {err}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
