"""Print the predicted aircraft variant and confidence for each image."""

import argparse
import re
from pathlib import Path

from train_aircraft import DEFAULT_CHECKPOINT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Image file or folder of images")
    parser.add_argument("--weights", type=Path, default=DEFAULT_CHECKPOINT.with_name("best.pt"))
    parser.add_argument("--device", default="0", help="GPU index or 'cpu' (default: 0)")
    parser.add_argument("--imgsz", type=int, help="Override the checkpoint's training image size")
    args = parser.parse_args()

    if not args.source.exists():
        parser.error(f"Image source not found: {args.source}")
    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}. Pass its path with --weights.")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    if model.task != "classify":
        parser.error("Choose a classification checkpoint.")
    imgsz = args.imgsz or (model.ckpt or {}).get("train_args", {}).get("imgsz", 320)
    results = model.predict(
        source=str(args.source.resolve()), imgsz=imgsz, device=args.device,
        stream=True, verbose=False,
    )
    for result in results:
        prediction = result.probs
        variant = re.sub(r"^\d{3} ", "", result.names[prediction.top1])
        print(f"{Path(result.path).name}: {variant} ({prediction.top1conf.item():.1%})")


if __name__ == "__main__":
    main()
