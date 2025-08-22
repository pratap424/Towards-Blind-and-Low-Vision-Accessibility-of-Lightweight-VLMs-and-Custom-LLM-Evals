#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import subprocess


def extract_keyframes(video_path: Path, out_dir: Path, max_frames: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use ffmpeg select scene change or uniform sampling; here uniform (every N frames)
    # Take first max_frames frames
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vf", f"select='not(mod(n, max(1, floor(n/{max_frames}))))',setpts=N/FRAME_RATE/TB",
        "-vsync", "vfr",
        str(out_dir / "%03d.jpg"),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description="Extract up to N keyframes from a video using ffmpeg.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_frames", type=int, default=5)
    parser.add_argument("--manifest", type=str, default="")
    args = parser.parse_args()

    video = Path(args.video)
    out_dir = Path(args.output)
    extract_keyframes(video, out_dir, args.max_frames)

    if args.manifest:
        meta = {
            "video": str(video),
            "frames_dir": str(out_dir),
            "max_frames": args.max_frames,
        }
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main() 