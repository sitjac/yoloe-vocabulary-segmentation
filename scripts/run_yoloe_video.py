#!/usr/bin/env python3
"""Run YOLOE open-vocabulary media segmentation locally."""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor


MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt"
)
TEXT_MODEL_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts"
)
DEFAULT_PROMPT = "A cute white fluffy cartoon mascot with pink scarf"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLOE open-vocabulary segmentation on an image or video."
    )
    parser.add_argument(
        "--input",
        default=None,
        type=Path,
        help="Path to a source image or video. This is preferred over --input-video.",
    )
    parser.add_argument(
        "--input-video",
        default=None,
        type=Path,
        help="Deprecated alias for video input, for example data/test.mp4.",
    )
    parser.add_argument(
        "--model",
        default=Path("models/yoloe-26x-seg.pt"),
        type=Path,
        help="Local YOLOE model path. It is downloaded if missing.",
    )
    parser.add_argument(
        "--text-model",
        default=Path("models/mobileclip2_b.ts"),
        type=Path,
        help="Local MobileCLIP text encoder path. It is downloaded if missing.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Open-vocabulary target prompt. Can be passed multiple times.",
    )
    parser.add_argument(
        "--label",
        action="append",
        default=None,
        help="Display label for each prompt. Defaults to the prompt text.",
    )
    parser.add_argument(
        "--conf", default=0.05, type=float, help="Confidence threshold."
    )
    parser.add_argument("--iou", default=0.1, type=float, help="NMS IoU threshold.")
    parser.add_argument(
        "--max-det", default=1, type=int, help="Maximum detections per frame."
    )
    parser.add_argument("--vid-stride", default=1, type=int, help="Frame stride.")
    parser.add_argument(
        "--device",
        default="0",
        help="Ultralytics device value, for example 0, cpu, or cuda:0.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputs"),
        type=Path,
        help="Directory for intermediate and final outputs.",
    )
    parser.add_argument(
        "--scale",
        default="1080:-2",
        help="FFmpeg scale expression for the final mp4. Use original to disable.",
    )
    parser.add_argument("--seed", default=42, type=int, help="Random seed.")
    return parser.parse_args()


def resolve_input(args: argparse.Namespace) -> Path:
    if args.input and args.input_video:
        raise ValueError("Use either --input or --input-video, not both")
    input_path = args.input or args.input_video
    if input_path is None:
        raise ValueError("Provide --input with an image/video path")
    return input_path.expanduser().resolve()


def media_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(
        f"Unsupported input extension: {suffix}. "
        f"Images: {sorted(IMAGE_EXTENSIONS)}. Videos: {sorted(VIDEO_EXTENSIONS)}."
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_file(path: Path, url: str, description: str) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {description} to {path}...")
    subprocess.run(
        ["curl", "-L", url, "-o", str(path)],
        check=True,
    )


def video_properties(input_video: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {input_video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video properties for: {input_video}")
    return fps, width, height


def merge_audio(
    yolo_video: Path,
    input_video: Path,
    final_video: Path,
    scale: str,
) -> None:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found; leaving silent YOLO output at:", yolo_video)
        return

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(yolo_video),
        "-i",
        str(input_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-vcodec",
        "libx264",
        "-preset",
        "ultrafast",
    ]
    if scale != "original":
        command.extend(["-vf", f"scale={scale}"])
    command.extend(["-c:a", "copy", "-shortest", str(final_video)])

    print("Merging audio and compressing with ffmpeg...")
    subprocess.run(command, check=True)


def load_model(model_path: Path, prompts: list[str]) -> YOLOE:
    print("Loading model:", model_path)
    model = YOLOE(str(model_path))
    model.set_classes(prompts)
    return model


def predict_image(
    model: YOLOE,
    input_image: Path,
    output_dir: Path,
    labels: list[str],
    args: argparse.Namespace,
) -> Path:
    output_image = output_dir / f"{input_image.stem}_yoloe{input_image.suffix.lower()}"
    short_names = {index: label for index, label in enumerate(labels)}
    print(f"Running image inference on {input_image}...")
    results = model.predict(
        source=str(input_image),
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        save=False,
        device=args.device,
        stream=False,
        predictor=YOLOEVPSegPredictor,
    )
    if not results:
        raise RuntimeError(f"No prediction result returned for image: {input_image}")
    result = results[0]
    result.names = short_names
    plotted = result.plot()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_image), plotted):
        raise RuntimeError(f"Cannot write output image: {output_image}")
    print("Final output:", output_image)
    return output_image


def predict_video(
    model: YOLOE,
    input_video: Path,
    output_dir: Path,
    labels: list[str],
    args: argparse.Namespace,
) -> Path:
    basename = input_video.stem
    yolo_output = output_dir / f"{basename}_yoloe.avi"
    final_output = output_dir / f"compressed_{basename}.mp4"

    fps, width, height = video_properties(input_video)
    writer = cv2.VideoWriter(
        str(yolo_output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {yolo_output}")

    short_names = {index: label for index, label in enumerate(labels)}
    print(f"Running video inference on {input_video}...")
    results = model.predict(
        source=str(input_video),
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        save=False,
        device=args.device,
        stream=True,
        vid_stride=args.vid_stride,
        predictor=YOLOEVPSegPredictor,
    )

    frame_count = 0
    for result in results:
        result.names = short_names
        writer.write(result.plot())
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames")
    writer.release()

    print(f"Inference done. Frames: {frame_count}. YOLO video: {yolo_output}")
    merge_audio(yolo_output, input_video, final_output, args.scale)
    output = final_output if final_output.exists() else yolo_output
    print("Final output:", output)
    return output


def main() -> None:
    args = parse_args()
    input_path = resolve_input(args)
    model_path = args.model.expanduser().resolve()
    text_model_path = args.text_model.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    kind = media_kind(input_path)

    prompts = args.prompt or [DEFAULT_PROMPT]
    labels = args.label or ["target"] * len(prompts)
    if len(labels) != len(prompts):
        raise ValueError("--label count must match --prompt count")

    seed_everything(args.seed)
    download_file(model_path, MODEL_URL, "YOLOE model")
    download_file(text_model_path, TEXT_MODEL_URL, "MobileCLIP text encoder")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ultralytics looks up mobileclip2_b.ts by filename in the process cwd.
    cwd_text_model = Path.cwd() / text_model_path.name
    if text_model_path != cwd_text_model and not cwd_text_model.exists():
        shutil.copy2(text_model_path, cwd_text_model)

    model = load_model(model_path, prompts)
    if kind == "image":
        predict_image(model, input_path, output_dir, labels, args)
    else:
        predict_video(model, input_path, output_dir, labels, args)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
