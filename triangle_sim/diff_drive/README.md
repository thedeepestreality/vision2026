# Camera-guided differential-drive robot

From the repository root, using the existing triangle simulation dependencies:

```powershell
python -m pip install -r triangle_sim/requirements.txt
python triangle_sim/diff_drive/run.py
```

The left panel shows the robot and target from above; the right panel is its
640x480 forward-facing camera. The white target board moves sideways periodically.
Green lines mark the image center and dead-band boundaries. Q, Esc, or closing
the window exits. `--gui` also opens PyBullet's interactive scene window.
The default run lasts 24 simulated seconds (two target cycles).

The simulation reuses `triangle_webcam/run_opencv.py` for RGB triangle detection.
Like `triangle_webcam/run_dir.py`, it uses the **apex horizontal coordinate**:

- Apex left of pixel 270: left wheel stopped, right wheel forward.
- Apex right of pixel 370: left wheel forward, right wheel stopped.
- Apex inside the band: both wheels stopped.
- Missing or ambiguous detection: both wheels stopped.

Wheel speeds are 3 rad/s, rather than serial PWM values. One-wheel turns also
translate the robot, matching the real controller's command pattern. There is
no explicit forward-following or distance controller. Only horizontal centering
is controlled; the target need not be vertically centered.

For smoother turning in place, try the proportional controller:

```powershell
python triangle_sim/diff_drive/run.py --controller proportional --deadband 5
```

Its yaw command is `omega = clip(-gain*(u-width/2)/(width/2), -1, 1)` outside
the dead band. A rightward image error requires a clockwise turn. The wheel
commands are `left = -omega*track/(2*radius)` and
`right = omega*track/(2*radius)`.

## Motion model

The robot has a visible chassis, two wheel joints, and a camera rigidly mounted
ahead of the chassis. Its camera looks along robot +X, with image up along +Z.
Wheel radius is 0.08 m; track width is 0.30 m. Ideal no-slip kinematics are
integrated using exact constant-twist motion at each control step:

```text
v     = radius * (right + left) / 2
omega = radius * (right - left) / track
xdot  = v*cos(yaw)
ydot  = v*sin(yaw)
```

PyBullet renders the scene; pose and wheel angles are set kinematically.
This models ideal wheel-speed tracking, not motor torque, contact friction,
slipping, or collision dynamics. The control receives detected pixels only;
target world position is used to animate the board, not to steer the robot.

## Headless validation and output

```powershell
python triangle_sim/diff_drive/run.py --headless
python triangle_sim/diff_drive/run.py --headless --controller proportional --deadband 5
```

The run saves `initial.png`, `final.png`, `samples.png`, and `history.csv` under
`triangle_sim/diff_drive/output`. The CSV records simulated time, apex error,
wheel commands, planar robot pose, and detection count. `--output-dir` overrides
the destination. Headless mode checks that exactly one triangle is detected
throughout and that RMS horizontal error after an initial settling interval is
below `max(15, deadband+15)` pixels. This is a tracking test, not a requirement
to reach zero error while the target moves.

Validation over one 12-second cycle at 10 control frames/s detected the target
in all 120 frames for both controllers. Settled RMS horizontal errors were
31.84 pixels for the 50-pixel dead-band controller and 14.40 pixels for the
proportional controller with a 5-pixel dead band.

Useful options: `--seconds 24`, `--fps 20`, `--amplitude 0.8` (meters),
`--period 12` (seconds), `--yaw -0.20` (initial radians), `--deadband 50`
(pixels), and `--gain 2`. Larger excursions or slower control may lose the
target; headless mode reports that failure. Live execution uses fixed simulated
time steps and may run slower than real time if rendering is slow.
