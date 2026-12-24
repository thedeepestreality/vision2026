"""Turn a differential-drive robot toward a moving, RGB-detected triangle."""
import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from scene import DriveScene, WIDTH, HEIGHT, WHEEL_RADIUS, TRACK

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "triangle_webcam"))
sys.path.insert(0, str(ROOT / "src"))
from run_opencv import find_triangles_opencv
from find_triangle import annotate_triangles


def wheel_command(apex_x, controller, deadband, gain):
    if apex_x is None:
        return 0.0, 0.0
    error = apex_x-WIDTH/2
    if abs(error) <= deadband:
        return 0.0, 0.0
    if controller == "deadband":
        # Same one-wheel-at-a-time behavior as triangle_webcam/run_dir.py.
        return (0.0, 3.0) if error < 0 else (3.0, 0.0)
    # Image right is robot -Y: positive pixel error requires negative yaw.
    omega = np.clip(-gain*error/(WIDTH/2), -1.0, 1.0)
    return -omega*TRACK/(2*WHEEL_RADIUS), omega*TRACK/(2*WHEEL_RADIUS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--controller", choices=["deadband", "proportional"], default="deadband")
    parser.add_argument("--seconds", type=float, default=24)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--amplitude", type=float, default=0.8, help="Target lateral excursion, m")
    parser.add_argument("--period", type=float, default=12)
    parser.add_argument("--yaw", type=float, default=-0.20, help="Initial robot yaw, rad")
    parser.add_argument("--deadband", type=float, default=50, help="Half width in pixels")
    parser.add_argument("--gain", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    if (not all(np.isfinite(v) for v in (args.seconds, args.amplitude, args.period,
                                        args.yaw, args.deadband, args.gain))
            or args.seconds <= 0 or args.fps <= 0 or args.period <= 0
            or args.amplitude < 0 or not 0 <= args.deadband < WIDTH/2 or args.gain <= 0
            or (args.gui and args.headless)):
        parser.error("Use finite valid parameters; --headless conflicts with --gui")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scene = DriveScene(args.gui, args.amplitude, args.period, args.yaw)
    history, snapshots = [], []
    dt = 1/args.fps
    steps = max(1, int(np.ceil(args.seconds*args.fps)))
    try:
        for step in range(steps):
            started = time.perf_counter()
            t = step*dt
            scene.set_target(t)
            image = scene.render()
            triangles = find_triangles_opencv(image)
            # Ambiguous detections also stop the robot.
            apex = float(triangles[0][0, 0]) if len(triangles) == 1 else None
            left, right = wheel_command(apex, args.controller, args.deadband, args.gain)
            error = apex-WIDTH/2 if apex is not None else float("nan")
            history.append([t, error, left, right, *scene.pose, len(triangles)])
            camera = annotate_triangles(image, triangles)
            for x in (WIDTH/2-args.deadband, WIDTH/2, WIDTH/2+args.deadband):
                cv2.line(camera, (round(x), 0), (round(x), HEIGHT-1), (0, 180, 0), 1)
            overview = scene.render(overview=True)
            for tile, title in ((camera, f"Camera | error={error:.1f}px | L={left:.1f} R={right:.1f}"),
                                (overview, f"Differential drive | {args.controller} | t={t:.2f}s")):
                cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 220), 1, cv2.LINE_AA)
            display = np.hstack((overview, camera))
            if step == 0:
                cv2.imwrite(str(args.output_dir / "initial.png"), display)
            if step % max(1, steps//4) == 0 and len(snapshots) < 4:
                snapshots.append(display.copy())
            if not args.headless:
                title = "Triangle differential drive | Q/Esc: quit"
                cv2.imshow(title, display)
                delay = max(1, round(1000*(dt-(time.perf_counter()-started))))
                if (cv2.waitKey(delay) & 0xFF in (27, ord("q"))
                        or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1):
                    break
            scene.advance(left, right, dt)
        cv2.imwrite(str(args.output_dir / "final.png"), display)
        cv2.imwrite(str(args.output_dir / "samples.png"), np.vstack(snapshots))
        data = np.asarray(history)
        np.savetxt(args.output_dir / "history.csv", data, delimiter=",", comments="",
                   header="time,error_pixels,left_rad_s,right_rad_s,x,y,yaw,detections")
        valid = np.isfinite(data[:, 1])
        settled = data[(data[:, 0] >= min(2, args.seconds/2)) & valid, 1]
        rms = np.sqrt(np.mean(settled**2)) if len(settled) else float("nan")
        print(f"Detected {valid.sum()}/{len(data)} frames; settled RMS horizontal error {rms:.2f}px")
        if args.headless and (not valid.all() or not np.isfinite(rms)
                              or rms > max(15, args.deadband+15)):
            raise AssertionError("Target lost or horizontal tracking error too large")
    finally:
        scene.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
