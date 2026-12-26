#!/usr/bin/env python3
"""
Face swap for bilder og video.

Bytter ansiktet i et bilde eller en video mot et nytt ansiktsbilde.

Eksempler:
  # Bilde -> bilde
  python faceswap.py --source nytt_ansikt.jpg --target bilde.jpg --output ut.jpg

  # Video -> video (lyd beholdes)
  python faceswap.py --source nytt_ansikt.jpg --target film.mp4 --output ut.mp4

Krever: se requirements.txt, ffmpeg i PATH og modellfilen inswapper_128.onnx.
Bruk kun på ansikter du har samtykke til å bruke.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import insightface
from insightface.app import FaceAnalysis

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def die(msg: str) -> None:
    print(f"FEIL: {msg}", file=sys.stderr)
    sys.exit(1)


def load_models(model_path: Path, use_gpu: bool, det_size: int):
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_gpu
        else ["CPUExecutionProvider"]
    )
    analyser = FaceAnalysis(name="buffalo_l", providers=providers)
    analyser.prepare(ctx_id=0 if use_gpu else -1, det_size=(det_size, det_size))
    swapper = insightface.model_zoo.get_model(str(model_path), providers=providers)
    return analyser, swapper


def largest_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def get_source_face(analyser, source_path: Path):
    img = cv2.imread(str(source_path))
    if img is None:
        die(f"Kunne ikke lese kildebildet: {source_path}")
    faces = analyser.get(img)
    if not faces:
        die("Fant ingen ansikt i kildebildet. Bruk et tydelig, forfra-bilde.")
    if len(faces) > 1:
        print("Advarsel: flere ansikt i kildebildet, bruker det største.")
    return largest_face(faces)


def swap_frame(frame, analyser, swapper, source_face, only_largest: bool):
    faces = analyser.get(frame)
    if not faces:
        return frame
    targets = [largest_face(faces)] if only_largest else faces
    out = frame
    for face in targets:
        out = swapper.get(out, face, source_face, paste_back=True)
    return out


def process_image(args, analyser, swapper, source_face) -> None:
    frame = cv2.imread(str(args.target))
    if frame is None:
        die(f"Kunne ikke lese målbildet: {args.target}")
    result = swap_frame(frame, analyser, swapper, source_face, args.only_largest)
    if not cv2.imwrite(str(args.output), result):
        die(f"Kunne ikke skrive {args.output}")
    print(f"Ferdig: {args.output}")


def mux_audio(video_no_audio: Path, original: Path, output: Path) -> None:
    if shutil.which("ffmpeg") is None:
        die("ffmpeg mangler i PATH. Installer ffmpeg for å beholde lyd.")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_no_audio),
        "-i", str(original),
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-shortest",
        str(output),
    ]
    subprocess.run(cmd, check=True)


def process_video(args, analyser, swapper, source_face) -> None:
    cap = cv2.VideoCapture(str(args.target))
    if not cap.isOpened():
        die(f"Kunne ikke åpne videoen: {args.target}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / "silent.mp4"
        writer = cv2.VideoWriter(
            str(silent), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            die("Kunne ikke åpne videoskriver.")

        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(swap_frame(frame, analyser, swapper, source_face, args.only_largest))
            idx += 1
            if idx % 50 == 0 or idx == total:
                pct = f" ({100 * idx / total:.0f}%)" if total else ""
                print(f"  bilde {idx}/{total or '?'}{pct}", flush=True)

        cap.release()
        writer.release()
        mux_audio(silent, args.target, args.output)
    print(f"Ferdig: {args.output}  ({idx} bilder, {fps:.2f} fps)")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Face swap for bilder og video.")
    p.add_argument("--source", required=True, type=Path, help="Bilde med det nye ansiktet.")
    p.add_argument("--target", required=True, type=Path, help="Bilde eller video som skal endres.")
    p.add_argument("--output", required=True, type=Path, help="Utfil (.jpg/.png eller .mp4).")
    p.add_argument("--model", type=Path, default=Path("models/inswapper_128.onnx"),
                   help="Sti til inswapper_128.onnx.")
    p.add_argument("--gpu", action="store_true", help="Bruk CUDA-GPU hvis tilgjengelig.")
    p.add_argument("--det-size", type=int, default=640, help="Detektorstørrelse (320/640).")
    p.add_argument("--only-largest", action="store_true",
                   help="Bytt bare det største ansiktet i hvert bilde/hver frame.")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    if not args.source.is_file():
        die(f"Finner ikke kildebildet: {args.source}")
    if not args.target.is_file():
        die(f"Finner ikke målfilen: {args.target}")
    if not args.model.is_file():
        die(f"Finner ikke modellen: {args.model}. Se README for nedlasting.")

    t_ext = args.target.suffix.lower()
    o_ext = args.output.suffix.lower()
    if t_ext in IMAGE_EXT:
        if o_ext not in IMAGE_EXT:
            die("Bilde inn -> bilde ut (f.eks. .jpg eller .png).")
        mode = "image"
    elif t_ext in VIDEO_EXT:
        if o_ext not in VIDEO_EXT:
            die("Video inn -> video ut (f.eks. .mp4).")
        mode = "video"
    else:
        die(f"Ukjent målformat: {t_ext}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print("Laster modeller ...")
    analyser, swapper = load_models(args.model, args.gpu, args.det_size)
    source_face = get_source_face(analyser, args.source)

    if mode == "image":
        process_image(args, analyser, swapper, source_face)
    else:
        process_video(args, analyser, swapper, source_face)


if __name__ == "__main__":
    main()
