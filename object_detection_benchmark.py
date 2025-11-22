#!/usr/bin/env python3
import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np


def create_net(proto_path: str, model_path: str) -> cv2.dnn_Net:
    """Load MobileNet-SSD model using OpenCV's DNN module."""
    net = cv2.dnn.readNetFromCaffe(proto_path, model_path)

    # Force CPU for fair comparison between architectures
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    return net


def run_once(
    video_path: str,
    net: cv2.dnn_Net,
    conf_thresh: float = 0.5,
    target_detections: int = 100,
) -> dict:
    """
    Run object detection over the video until target_detections is reached.
    Returns a dict with frames processed, total detections, and elapsed time.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_detections = 0
    frame_count = 0
    start_time = None
    end_time = None

    while True:
        ret, frame = cap.read()
        if not ret:
            # End of video
            break

        frame_count += 1

        # Prepare blob: MobileNet-SSD expects 300x300 with specific scaling
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=0.007843,
            size=(300, 300),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False,
        )
        net.setInput(blob)

        # Start timing on first inference
        if start_time is None:
            start_time = time.perf_counter()

        detections = net.forward()

        # detections: [1, 1, N, 7]
        # Fields: [image_id, label, confidence, x_min, y_min, x_max, y_max]
        num_detections = detections.shape[2]
        for i in range(num_detections):
            confidence = float(detections[0, 0, i, 2])
            if confidence < conf_thresh:
                continue

            # Count every bounding box above threshold as one "object"
            total_detections += 1

            if total_detections >= target_detections:
                end_time = time.perf_counter()
                break

        if total_detections >= target_detections:
            break

    cap.release()

    if start_time is not None and end_time is not None:
        elapsed = end_time - start_time
    else:
        elapsed = None  # Did not reach target_detections

    return {
        "frames_processed": frame_count,
        "total_detections": total_detections,
        "elapsed_seconds": elapsed,
    }


def run_benchmark(
    video_path: str,
    proto_path: str,
    model_path: str,
    runs: int,
    csv_output: Path | None,
) -> None:
    """Run multiple benchmark runs and optionally save to CSV."""
    net = create_net(proto_path, model_path)

    results = []
    for run_idx in range(1, runs + 1):
        print(f"\n=== Run {run_idx}/{runs} ===")
        result = run_once(video_path, net)
        results.append(result)

        if result["elapsed_seconds"] is None:
            print("Did not reach 100 detections in this run.")
        else:
            print(f"Frames processed:   {result['frames_processed']}")
            print(f"Total detections:   {result['total_detections']}")
            print(f"Elapsed (seconds):  {result['elapsed_seconds']:.4f}")

    # Summary
    valid_times = [r["elapsed_seconds"] for r in results if r["elapsed_seconds"] is not None]
    if valid_times:
        avg = statistics.mean(valid_times)
        std = statistics.pstdev(valid_times) if len(valid_times) > 1 else 0.0
        print("\n=== Summary ===")
        print(f"Valid runs:               {len(valid_times)}/{runs}")
        print(f"Average time (s):         {avg:.4f}")
        print(f"Std dev time (s):         {std:.4f}")
    else:
        print("\nNo valid runs (never reached 100 detections).")

    # CSV export
    if csv_output is not None:
        csv_output = csv_output.resolve()
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["run", "frames_processed", "total_detections", "elapsed_seconds"]

        with csv_output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for idx, r in enumerate(results, start=1):
                row = {
                    "run": idx,
                    "frames_processed": r["frames_processed"],
                    "total_detections": r["total_detections"],
                    "elapsed_seconds": r["elapsed_seconds"]
                    if r["elapsed_seconds"] is not None
                    else "",
                }
                writer.writerow(row)

        print(f"\nSaved detailed results to: {csv_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark object detection time for first 100 detections using MobileNet-SSD."
    )
    parser.add_argument(
        "--video",
        type=str,
        default="traffic.mp4",
        help="Path to video file (downloaded from the provided YouTube link).",
    )
    parser.add_argument(
        "--proto",
        type=str,
        default="MobileNetSSD_deploy.prototxt",
        help="Path to MobileNet-SSD prototxt file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="MobileNetSSD_deploy.caffemodel",
        help="Path to MobileNet-SSD caffemodel file.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of benchmark runs to perform.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional CSV file to write detailed run results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv) if args.csv is not None else None
    run_benchmark(
        video_path=args.video,
        proto_path=args.proto,
        model_path=args.model,
        runs=args.runs,
        csv_output=csv_path,
    )


if __name__ == "__main__":
    main()
