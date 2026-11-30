"""Prepare the official FGVC-Aircraft variant splits and train YOLO11."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "runs"
RUN_NAME = "fgvc-aircraft"
DATASET = ROOT / "datasets" / "fgvc-aircraft-yolo"
DEFAULT_CHECKPOINT = PROJECT / RUN_NAME / "weights" / "last.pt"
SPLITS = ("train", "val", "test")


def prepare_dataset(source: Path, target: Path) -> None:
    from PIL import Image

    source = source.resolve()
    if (source / "data").is_dir():
        source = source / "data"
    if target.exists():
        raise ValueError(f"Dataset already exists at {target}. Use --data to train on it.")

    annotations = {}
    seen = set()
    for split in SPLITS:
        rows = []
        annotation = source / f"images_variant_{split}.txt"
        for line in annotation.read_text(encoding="utf-8").splitlines():
            image_id, variant = line.split(maxsplit=1)
            if not re.fullmatch(r"[0-9]+", image_id) or image_id in seen:
                raise ValueError(f"Invalid or repeated image ID {image_id!r} in {annotation}")
            seen.add(image_id)
            rows.append((image_id, variant.strip()))
        annotations[split] = rows

    variants = sorted({variant for _, variant in annotations["train"]})
    for split, rows in annotations.items():
        if len(variants) != 100 or {variant for _, variant in rows} != set(variants):
            raise ValueError(f"Expected all 100 FGVC-Aircraft variants in {split}.")

    # A numeric prefix preserves a consistent class order and avoids Windows name collisions.
    unsafe_characters = re.compile(r"[^\w .()-]")
    folders = {
        variant: f"{index:03d} {unsafe_characters.sub('-', variant).rstrip(' .')}"
        for index, variant in enumerate(variants)
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="aircraft-", dir=target.parent) as staging:
        prepared = Path(staging) / "dataset"
        for split, rows in annotations.items():
            print(f"Preparing {split} ({len(rows)} images)...", flush=True)
            for folder in folders.values():
                (prepared / split / folder).mkdir(parents=True)
            for image_id, variant in rows:
                filename = f"{image_id}.jpg"
                with Image.open(source / "images" / filename) as image:
                    if image.height <= 20:
                        raise ValueError(f"Image {filename} is too short to crop the banner.")
                    cropped = image.crop((0, 0, image.width, image.height - 20))
                    cropped.convert("RGB").save(prepared / split / folders[variant] / filename, quality=95)
        prepared.rename(target)
    print(f"Prepared dataset at {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, metavar="EXTRACTED_DATASET")
    mode.add_argument("--resume", nargs="?", const=DEFAULT_CHECKPOINT, type=Path, metavar="CHECKPOINT")
    parser.add_argument("--data", type=Path, help=f"YOLO classification directory (default: {DATASET})")
    parser.add_argument("--model", default="yolo11s-cls.pt", help="Initial classification weights")
    parser.add_argument("--name", default=RUN_NAME, help="Name for a new run")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data = (args.data or DATASET).resolve()

    try:
        if args.prepare:
            prepare_dataset(args.prepare, data)
            return 0

        if args.resume:
            checkpoint = args.resume.resolve()
            if not checkpoint.is_file():
                parser.error(f"Checkpoint not found: {checkpoint}")
        else:
            for split in ("train", "val"):
                if not (data / split).is_dir():
                    parser.error(f"Missing {data / split}. Prepare the dataset with --prepare first.")

        import torch
        from ultralytics import YOLO

        if not torch.cuda.is_available():
            parser.error("PyTorch cannot see CUDA. Install CUDA-enabled PyTorch and check the NVIDIA driver.")
        print(f"Training on {torch.cuda.get_device_name(0)}", flush=True)

        if args.resume:
            model = YOLO(str(checkpoint), task="classify")
            state = model.ckpt
            if not state or state.get("epoch", -1) < 0 or state.get("optimizer") is None:
                parser.error("This checkpoint has no training state. Try a numbered epoch checkpoint or use --model for a new run.")
            if state["epoch"] + 1 >= state["train_args"]["epochs"]:
                parser.error("This checkpoint reached its epoch limit. Use --model to start a new run from its weights.")
            resume_options = {"data": str(data)} if args.data else {}
            model.train(resume=True, device=0, **resume_options)
        else:
            YOLO(args.model, task="classify").train(
                data=str(data), project=str(PROJECT), name=args.name,
                epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                device=0, amp=True, save=True, save_period=1, patience=0,
            )
    except KeyboardInterrupt:
        print("\nStopped. If an epoch finished, resume from last.pt or a numbered epoch checkpoint.")
        return 130
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
