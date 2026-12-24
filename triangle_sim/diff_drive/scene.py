"""Rendered differential-drive scene with ideal rolling wheel kinematics."""
import cv2
import numpy as np
import pybullet as p

WIDTH, HEIGHT = 640, 480
WHEEL_RADIUS, TRACK = 0.08, 0.30


class DriveScene:
    def __init__(self, gui=False, amplitude=0.8, period=12.0, yaw=-0.20):
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Cannot connect to PyBullet")
        self.amplitude, self.period = amplitude, period
        self.pose = np.array([0.0, 0.0, yaw])
        self.wheel_angles = np.zeros(2)
        self.projection = p.computeProjectionMatrixFOV(60, WIDTH/HEIGHT, 0.02, 20)
        self.floor = self.box([6, 6, 0.01], [2, 0, -0.02], [0.85, 0.85, 0.85, 1])
        chassis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.17, 0.12, 0.05],
                                     rgbaColor=[0.15, 0.45, 0.8, 1], physicsClientId=self.client)
        wheel = p.createVisualShape(
            p.GEOM_CYLINDER, radius=WHEEL_RADIUS, length=0.035,
            visualFrameOrientation=p.getQuaternionFromEuler([np.pi/2, 0, 0]),
            rgbaColor=[0.08, 0.08, 0.08, 1], physicsClientId=self.client)
        self.robot = p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=chassis,
            linkMasses=[0.1, 0.1], linkCollisionShapeIndices=[-1, -1],
            linkVisualShapeIndices=[wheel, wheel],
            linkPositions=[[0, TRACK/2, -0.04], [0, -TRACK/2, -0.04]],
            linkOrientations=[[0, 0, 0, 1]]*2,
            linkInertialFramePositions=[[0, 0, 0]]*2,
            linkInertialFrameOrientations=[[0, 0, 0, 1]]*2,
            linkParentIndices=[0, 0], linkJointTypes=[p.JOINT_REVOLUTE]*2,
            linkJointAxis=[[0, 1, 0]]*2, physicsClientId=self.client)
        self.camera = self.box([0.04, 0.035, 0.025], [0, 0, 0], [0.12, 0.12, 0.12, 1])
        # Vertical white board facing the robot; apex is higher than base vertices.
        self.board = self.box([0.015, 0.52, 0.40], [3.02, 0, 0.45], [1, 1, 1, 1])
        vertices = [[0, 0, 0.22], [0, -0.14, -0.15], [0, 0.14, -0.15]]
        shape = p.createVisualShape(p.GEOM_MESH, vertices=vertices,
                                   indices=[0, 1, 2, 0, 2, 1],
                                   rgbaColor=[0.01, 0.01, 0.01, 1], physicsClientId=self.client)
        self.marker = p.createMultiBody(baseVisualShapeIndex=shape, physicsClientId=self.client)
        p.resetDebugVisualizerCamera(4, 0, -65, [1.5, 0, 0], physicsClientId=self.client)
        self.update_robot()
        self.set_target(0)

    def box(self, half, position, color):
        shape = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color,
                                    physicsClientId=self.client)
        return p.createMultiBody(baseVisualShapeIndex=shape, basePosition=position,
                                 physicsClientId=self.client)

    def update_robot(self):
        x, y, yaw = self.pose
        quat = p.getQuaternionFromEuler([0, 0, yaw])
        p.resetBasePositionAndOrientation(self.robot, [x, y, 0.12], quat,
                                          physicsClientId=self.client)
        eye, _ = self.camera_pose()
        p.resetBasePositionAndOrientation(self.camera, eye, quat, physicsClientId=self.client)
        for joint, angle in enumerate(self.wheel_angles):
            p.resetJointState(self.robot, joint, float(angle), physicsClientId=self.client)

    def camera_pose(self):
        x, y, yaw = self.pose
        forward = np.array([np.cos(yaw), np.sin(yaw), 0])
        return np.array([x, y, 0.25]) + 0.22*forward, forward

    def advance(self, left, right, dt):
        """Wheel angular speeds in rad/s; exact constant-twist planar integration."""
        v = WHEEL_RADIUS*(left+right)/2
        omega = WHEEL_RADIUS*(right-left)/TRACK
        yaw = self.pose[2]
        if abs(omega) < 1e-10:
            self.pose[:2] += v*dt*np.array([np.cos(yaw), np.sin(yaw)])
        else:
            self.pose[:2] += v/omega*np.array([
                np.sin(yaw+omega*dt)-np.sin(yaw),
                np.cos(yaw)-np.cos(yaw+omega*dt)])
        self.pose[2] += omega*dt
        self.wheel_angles += dt*np.array([left, right])
        self.update_robot()

    def set_target(self, t):
        y = self.amplitude*np.sin(2*np.pi*t/self.period)
        for body, x in ((self.board, 3.02), (self.marker, 3.0)):
            p.resetBasePositionAndOrientation(body, [x, y, 0.45], [0, 0, 0, 1],
                                              physicsClientId=self.client)

    def render(self, overview=False):
        eye, forward = self.camera_pose()
        view = (p.computeViewMatrix([1.5, -0.1, 4.2], [1.5, 0, 0], [1, 0, 0])
                if overview else p.computeViewMatrix(eye, eye+forward, [0, 0, 1]))
        result = p.getCameraImage(WIDTH, HEIGHT, viewMatrix=view,
                                  projectionMatrix=self.projection,
                                  renderer=p.ER_TINY_RENDERER, shadow=0,
                                  lightAmbientCoeff=1, lightDiffuseCoeff=0,
                                  lightSpecularCoeff=0, physicsClientId=self.client)
        return cv2.cvtColor(np.asarray(result[2], dtype=np.uint8).reshape(HEIGHT, WIDTH, 4),
                            cv2.COLOR_RGBA2BGR)

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)
