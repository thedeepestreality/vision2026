"""Detect dark, non-equilateral isosceles triangles in a webcam stream."""

import argparse
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from find_triangle import annotate_triangles, find_triangles


def main(detector=find_triangles, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    args = parser.parse_args()
    run_camera(args.camera, detector)


def run_camera(camera_index, detector, on_detection=None):
    camera = cv2.VideoCapture(camera_index)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Could not open webcam {camera_index}.")

        # Keep the input small for both detectors.
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

        try:
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise SystemExit(f"Could not read a frame from webcam {camera_index}.")

                triangles = detector(frame)
                if on_detection is not None:
                    on_detection(bool(triangles))
                display = annotate_triangles(frame, triangles)
                cv2.imshow("Triangle webcam | Q/Esc: quit", display)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
    finally:
        camera.release()


if __name__ == "__main__":
    main()
