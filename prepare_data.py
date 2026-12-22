#!/usr/bin/env python3
"""Prepare an augmented train/val flag dataset for CNN training.

Reads clean flag images from raw_flags/ (e.g., India.png, Brazil.png), generates
augmented variations (slight perspective warp, random rotation, random cropping,
and brightness jitter) using Pillow and NumPy, and writes an ImageFolder-style
directory layout under dataset/train/<Country>/ and dataset/val/<Country>/.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Hard/confused flags (user-reported failures + their direct look-alike rivals)
# receive extra variations when --boost-multiplier > 1.
DEFAULT_BOOST_CLASSES = {
    "Northern_Ireland",
    "Scotland",
    "England",
    "Wales",
    "Netherlands",
    "Luxembourg",
    "Caribbean_Netherlands",  # Bonaire
    "Macau",                  # Macao
    "French_Southern_and_Antarctic_Lands",
    "Pitcairn_Islands",
    "Georgia",
    "Gabon",
    "Gambia",
    "Ghana",
    "Guam",
    "Honduras",
    "Nicaragua",
    "Hungary",
    "Tajikistan",
    "Mali",
    "Senegal",
    "Nauru",
    "Syria",
    "Chad",
    "Romania",
    "Norway",                 # Also covers Bouvet Island & Svalbard and Jan Mayen
    "France",                 # Also covers Saint Martin
}

# Priority confusion pairs receive 2x extra samples on top of the boosted
# count (i.e. 4x base = 96 variations each).
PRIORITY_BOOST_CLASSES = {
    "Georgia",
    "Gabon",
    "Syria",
    "Ghana",
    "French_Southern_and_Antarctic_Lands",
    "Pitcairn_Islands",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an augmented train/val flag dataset from clean images "
            "using Pillow and NumPy."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("raw_flags"),
        help="Input directory containing clean flag images (default: raw_flags).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("dataset"),
        help="Output directory where train/ and val/ folders are created (default: dataset).",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=24,
        help="Base total images per country across train and val (default: 24).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.25,
        help="Fraction of images assigned to val/ (default: 0.25).",
    )
    parser.add_argument(
        "--boost-multiplier",
        type=int,
        default=2,
        help="Sample multiplier for hard/look-alike classes (default: 2).",
    )
    parser.add_argument(
        "--boost-classes",
        type=str,
        default="",
        help=(
            "Optional comma-separated list of class names to oversample. "
            "Leave empty to use the built-in hard/look-alike flag set."
        ),
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Output square image width and height in pixels (default: 224).",
    )
    parser.add_argument(
        "--max-angle",
        type=float,
        default=10.0,
        help="Maximum random rotation angle in degrees (+/-) (default: 10.0).",
    )
    parser.add_argument(
        "--perspective",
        type=float,
        default=0.06,
        help="Maximum corner shift fraction for perspective warp (default: 0.06).",
    )
    parser.add_argument(
        "--crop-min",
        type=float,
        default=1.0,
        help="Minimum random crop scale fraction in (0, 1] (default: 1.0, disabled for flags).",
    )
    parser.add_argument(
        "--brightness-min",
        type=float,
        default=0.92,
        help="Minimum gentle brightness multiplier (default: 0.92, preserves flag shades).",
    )
    parser.add_argument(
        "--brightness-max",
        type=float,
        default=1.08,
        help="Maximum gentle brightness multiplier (default: 1.08, preserves flag shades).",
    )
    parser.add_argument(
        "--format",
        choices=("png", "jpg"),
        default="png",
        help="Output image file format (default: png).",
    )
    parser.add_argument(
        "--keep-aspect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Letterbox-pad flags onto pure white to preserve exact aspect ratio (default: True).",
    )
    parser.add_argument(
        "--include-original",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include 1 clean un-augmented copy in train/ (default: True).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing out_dir/train and out_dir/val before generating.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits and augmentations (default: 42).",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.num_images < 1:
        raise ValueError("--num-images must be at least 1.")
    if not (0.0 <= args.val_split < 1.0):
        raise ValueError("--val-split must be in [0.0, 1.0).")
    if args.img_size < 16:
        raise ValueError("--img-size must be at least 16.")
    if args.max_angle < 0.0:
        raise ValueError("--max-angle must be non-negative.")
    if not (0.0 <= args.perspective < 0.35):
        raise ValueError("--perspective must be in [0.0, 0.35).")
    if not (0.1 <= args.crop_min <= 1.0):
        raise ValueError("--crop-min must be in [0.1, 1.0].")
    if args.brightness_min <= 0.0 or args.brightness_max < args.brightness_min:
        raise ValueError("Invalid brightness range: require 0 < min <= max.")


def sanitize_label(name: str) -> str:
    cleaned = name.strip()
    invalid = set('<>:"/\\|?*')
    cleaned = "".join("_" if ch in invalid else ch for ch in cleaned).strip(" .")
    if not cleaned:
        raise ValueError(f"Could not derive a valid class name from '{name}'.")
    return cleaned


def discover_images(raw_dir: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory '{raw_dir}' not found. "
            f"Create '{raw_dir}' and place clean flag images inside (e.g., India.png, Brazil.png)."
        )

    entries: list[tuple[str, Path]] = []
    skipped: list[str] = []
    seen_labels: dict[str, Path] = {}

    for path in sorted(raw_dir.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            skipped.append(f"{path.name} (unsupported extension)")
            continue
        label = sanitize_label(path.stem)
        label_key = label.lower()
        if label_key in seen_labels:
            skipped.append(
                f"{path.name} (duplicate class '{label}', already loaded from {seen_labels[label_key].name})"
            )
            continue
        seen_labels[label_key] = path
        entries.append((label, path))

    return entries, skipped


def load_flag_rgb(path: Path, bg_color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Load an image, respect EXIF orientation, and composite alpha onto pure white."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA", "P"):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (*bg_color, 255))
            composited = Image.alpha_composite(background, rgba)
            return composited.convert("RGB")
        return img.convert("RGB")


def resize_to_target(
    img: Image.Image,
    img_size: int,
    keep_aspect: bool,
    pad_color: tuple[int, int, int],
) -> Image.Image:
    """Resize to (img_size, img_size), optionally preserving aspect ratio with letterboxing."""
    target = (img_size, img_size)
    if not keep_aspect:
        return img.resize(target, Image.Resampling.BICUBIC)
    return ImageOps.pad(
        img,
        target,
        method=Image.Resampling.BICUBIC,
        color=pad_color,
        centering=(0.5, 0.5),
    )


def find_perspective_coeffs(
    dst_points: Iterable[tuple[float, float]],
    src_points: Iterable[tuple[float, float]],
) -> tuple[float, ...]:
    """Compute the 8 coefficients for PIL.Image.Transform.PERSPECTIVE.

    Maps destination pixel coordinates (x, y) back to source pixel coordinates (u, v).
    """
    matrix = []
    rhs = []
    for (x, y), (u, v) in zip(dst_points, src_points):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(u)
        rhs.append(v)

    coeffs = np.linalg.solve(
        np.asarray(matrix, dtype=np.float64),
        np.asarray(rhs, dtype=np.float64),
    )
    return tuple(float(c) for c in coeffs)


def apply_perspective_warp(
    img: Image.Image,
    strength: float,
    rng: random.Random,
    fill_color: tuple[int, int, int],
) -> Image.Image:
    """Apply a slight random homography warp by shifting the 4 corners."""
    if strength <= 0.0:
        return img

    w, h = img.size
    dx = w * strength
    dy = h * strength

    src_pts = [
        (0.0, 0.0),
        (float(w), 0.0),
        (float(w), float(h)),
        (0.0, float(h)),
    ]
    dst_pts = [
        (rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
        (w + rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
        (w + rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
        (rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
    ]
    coeffs = find_perspective_coeffs(dst_pts, src_pts)
    return img.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill_color,
    )


def apply_random_rotation(
    img: Image.Image,
    max_angle: float,
    rng: random.Random,
    fill_color: tuple[int, int, int],
) -> Image.Image:
    if max_angle <= 0.0:
        return img
    angle = rng.uniform(-max_angle, max_angle)
    return img.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=fill_color,
    )


def apply_random_crop(
    img: Image.Image,
    crop_min: float,
    rng: random.Random,
) -> Image.Image:
    if crop_min >= 1.0:
        return img

    w, h = img.size
    scale_w = rng.uniform(crop_min, 1.0)
    scale_h = rng.uniform(crop_min, 1.0)
    crop_w = max(1, int(round(w * scale_w)))
    crop_h = max(1, int(round(h * scale_h)))

    left = rng.randint(0, w - crop_w)
    top = rng.randint(0, h - crop_h)
    return img.crop((left, top, left + crop_w, top + crop_h))


def apply_brightness_jitter(
    img: Image.Image,
    brightness_min: float,
    brightness_max: float,
    rng: random.Random,
) -> Image.Image:
    factor = rng.uniform(brightness_min, brightness_max)
    return ImageEnhance.Brightness(img).enhance(factor)


def random_neutral_fill(rng: random.Random) -> tuple[int, int, int]:
    """Generate a subtle neutral gray/off-white border fill to avoid black-corner artifacts."""
    base = rng.randint(150, 245)
    jitter = lambda: max(0, min(255, base + rng.randint(-12, 12)))
    return (jitter(), jitter(), jitter())


def augment_flag(
    base_img: Image.Image,
    args: argparse.Namespace,
    rng: random.Random,
) -> Image.Image:
    # Intentionally NO horizontal/vertical flips, NO random cropping (default crop_min=1.0),
    # and NO hue/saturation jitter so cantons, crosses, stripe order, and shades stay exact.
    # Letterbox padding always uses pure white (255, 255, 255) to match app.py inference.
    fill_color = random_neutral_fill(rng)
    white_pad = (255, 255, 255)
    img = base_img.copy()
    img = apply_perspective_warp(img, args.perspective, rng, fill_color)
    img = apply_random_rotation(img, args.max_angle, rng, fill_color)
    img = apply_random_crop(img, args.crop_min, rng)
    img = resize_to_target(img, args.img_size, args.keep_aspect, white_pad)
    img = apply_brightness_jitter(img, args.brightness_min, args.brightness_max, rng)
    return img


def save_image(img: Image.Image, out_path: Path, fmt: str) -> None:
    if fmt == "jpg":
        img.save(out_path, format="JPEG", quality=95)
    else:
        img.save(out_path, format="PNG")


def compute_split_counts(num_images: int, val_split: float) -> tuple[int, int]:
    if val_split == 0.0 or num_images == 1:
        return num_images, 0
    val_count = round(num_images * val_split)
    val_count = max(1, min(num_images - 1, val_count))
    train_count = num_images - val_count
    return train_count, val_count


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        entries, skipped = discover_images(args.raw_dir)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not entries:
        print(
            f"Error: No supported flag images found in '{args.raw_dir}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
            file=sys.stderr,
        )
        return 1

    start_time = time.perf_counter()
    rng = random.Random(args.seed)

    train_root = args.out_dir / "train"
    val_root = args.out_dir / "val"
    if args.clean:
        for split_dir in (train_root, val_root):
            if split_dir.exists():
                shutil.rmtree(split_dir)

    if args.boost_multiplier < 1:
        print("Error: --boost-multiplier must be at least 1.", file=sys.stderr)
        return 1

    boost_set = (
        {c.strip() for c in args.boost_classes.split(",") if c.strip()}
        if args.boost_classes.strip()
        else DEFAULT_BOOST_CLASSES
    )

    ext = args.format
    total_written = 0
    boosted_count = 0

    print(
        f"Preparing {len(entries)} countries -> base {args.num_images}/class "
        f"(x{args.boost_multiplier} for hard/look-alike classes, val_split={args.val_split}, "
        f"brightness=[{args.brightness_min}, {args.brightness_max}], "
        f"{args.img_size}x{args.img_size} {ext.upper()}, seed={args.seed})"
    )

    for label, img_path in entries:
        try:
            base_img = load_flag_rgb(img_path)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{img_path.name} (failed to load: {exc})")
            continue

        is_priority = label in PRIORITY_BOOST_CLASSES and args.boost_multiplier > 1
        is_boosted = label in boost_set and args.boost_multiplier > 1
        if is_priority:
            multiplier = args.boost_multiplier * 2
        elif is_boosted:
            multiplier = args.boost_multiplier
        else:
            multiplier = 1
        class_num_images = args.num_images * multiplier
        train_count, val_count = compute_split_counts(class_num_images, args.val_split)
        if is_boosted or is_priority:
            boosted_count += 1

        class_train_dir = train_root / label
        class_val_dir = val_root / label
        class_train_dir.mkdir(parents=True, exist_ok=True)
        if val_count > 0:
            class_val_dir.mkdir(parents=True, exist_ok=True)

        # Generate train images
        train_idx = 0
        if args.include_original and train_count > 0:
            clean_img = resize_to_target(
                base_img,
                args.img_size,
                args.keep_aspect,
                pad_color=(255, 255, 255),
            )
            save_image(clean_img, class_train_dir / f"{label}_{train_idx:03d}.{ext}", ext)
            train_idx += 1

        while train_idx < train_count:
            aug_img = augment_flag(base_img, args, rng)
            save_image(aug_img, class_train_dir / f"{label}_{train_idx:03d}.{ext}", ext)
            train_idx += 1

        # Generate val images (independently sampled variations)
        for val_idx in range(val_count):
            aug_img = augment_flag(base_img, args, rng)
            save_image(aug_img, class_val_dir / f"{label}_{val_idx:03d}.{ext}", ext)

        class_total = train_count + val_count
        total_written += class_total
        tag = f" [{multiplier}x]" if multiplier > 1 else ""
        if multiplier > 1 or total_written <= 120:
            print(f"  - {label:<24} train: {train_count:3d}  val: {val_count:3d}  total: {class_total:3d}{tag}")

    elapsed = time.perf_counter() - start_time
    print(
        f"\nDone in {elapsed:.2f}s. Wrote {total_written} images to '{args.out_dir}' "
        f"({boosted_count} boosted classes)."
    )

    if skipped:
        print("\nSkipped / warnings:")
        for item in skipped:
            print(f"  ! {item}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
