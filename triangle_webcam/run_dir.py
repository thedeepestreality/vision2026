"""Send differential-drive speed commands based on OpenCV triangle detection."""

import argparse
import sys

import serial

from run import run_camera
from run_opencv import find_triangles_opencv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=1, help="Webcam index (default: 0)")
    parser.add_argument("--port", default="COM11", help="Arduino serial port, e.g. COM3 or /dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    args = parser.parse_args()
    if args.baud <= 0:
        parser.error("--baud must be positive")

    try:
        with serial.Serial(args.port, baudrate=args.baud, write_timeout=0.25) as connection:
            def send_speeds(triangles):
                # print(triangles)
                if (bool(triangles)):
                    vertices = triangles[0][0]
                    d = vertices[0]
                    if (d < 270):
                        connection.write(b"0 30\n")
                    elif (d > 370):
                        connection.write(b"30 0\n")
                    else:
                        connection.write(b"0 0\n")
                else:
                    connection.write(b"0 0\n")

                # connection.write(b"30 30\n" if detected else b"0 0\n")

            try:
                run_camera(args.camera, find_triangles_opencv, send_speeds)
            finally:
                try:
                    send_speeds(False)
                except serial.SerialException as error:
                    print(f"Could not send stop command on {args.port}: {error}", file=sys.stderr)
    except serial.SerialException as error:
        raise SystemExit(f"Serial connection on {args.port} failed: {error}") from error
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
