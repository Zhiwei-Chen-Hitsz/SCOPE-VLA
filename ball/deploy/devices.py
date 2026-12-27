"""Ball hardware boundary. Only Arm writes to CAN, only on the caller's thread."""
from collections import deque
from contextlib import contextmanager, ExitStack
import fcntl
import math
import os
import subprocess
import threading
import time

import numpy as np
from wire import numbers, IMAGE

FORCE = 3.5
CHANNEL = "can0"


def fresh(packet):
    if packet is None or not -0.01 <= time.time() - packet.timestamp <= 0.15:
        raise RuntimeError("missing or stale CAN feedback")
    return packet.msg


def check_faults(foc, *, gripper=False):
    fields = ("sensor_status",) if gripper else ("collision_status", "stall_status")
    for key in ("voltage_too_low", "motor_overheating", "driver_overcurrent",
                "driver_overheating", "driver_error_status", *fields):
        if getattr(foc, key):
            raise RuntimeError("motor fault " + key)


class Arm:
    def __init__(self, robot, gripper):
        self.r, self.g = robot, gripper
        self.owns = False
        self.jaw_active = False

    def status(self):
        s = fresh(self.r.get_arm_status())
        if int(s.arm_status) or int(s.err_code):
            raise RuntimeError("controller fault " + str(s.arm_status))
        return s

    def enabled(self):
        ok = True
        for i in range(1, 7):
            f = fresh(self.r.get_driver_states(i)).foc_status
            check_faults(f)
            ok &= bool(f.driver_enable_status)
        return ok

    def owner(self):
        s = self.status()
        if int(s.ctrl_mode) != 1 or int(s.mode_feedback) != 1:
            raise RuntimeError("CAN J mode lost, no automatic takeover")

    def jaw(self):
        msg = fresh(self.g.get_gripper_status())
        check_faults(msg.foc_status, gripper=True)
        if msg.mode != "width" or not math.isfinite(float(msg.value)):
            raise RuntimeError("invalid gripper feedback or mode")
        return float(msg.value)

    def sample(self):
        if self.owns:
            self.owner()
            if not self.enabled():
                raise RuntimeError("driver disabled")
        joints = self.r.get_joint_angles()
        q = numbers([*fresh(joints), self.jaw()], (7,))
        return q, float(joints.timestamp)

    def acquire(self, stop):
        s = self.status()
        mode = int(s.ctrl_mode)
        if mode not in (0, 1) and not (mode == 2 and int(s.teach_status) == 2):
            raise RuntimeError("finish teaching and release other controllers first")
        self.sample()
        stop.check()
        # Explicit J mode only once. Later move_j calls must not reclaim manual control.
        self.r.set_auto_set_motion_mode_enabled(False)
        stop.check()
        self.owns = True
        self.r.set_motion_mode("j")
        until = time.monotonic() + 2
        while True:
            stop.check()
            s = self.status()
            if int(s.ctrl_mode) == 1 and int(s.mode_feedback) == 1:
                break
            if time.monotonic() >= until:
                raise RuntimeError("CAN J mode not confirmed")
            stop.sleep(.005)
        if not self.enabled():
            stop.check()
            self.r.enable()
            while not self.enabled():
                stop.check()
                self.owner()
                if time.monotonic() >= until:
                    raise RuntimeError("enable not confirmed")
                stop.sleep(.005)
        stop.check()
        self.sample()

    def send(self, action, stop):
        q = numbers(action, (7,))
        self.owner()
        stop.check()
        self.r.move_j(q[:6].tolist())
        stop.check()
        self.jaw_active = True
        self.g.move_gripper_m(value=float(q[6]), force=FORCE)

    def hold(self):
        # Absolutely no network / pending inference / ROS shutdown before this.
        # A failed jaw read must never prevent the arm from receiving its target.
        self.owner()
        q = list(map(float, fresh(self.r.get_joint_angles())))
        if len(q) != 6 or not all(map(math.isfinite, q)):
            raise RuntimeError("cannot hold with invalid joint feedback")
        self.r.move_j(q)
        tm = time.monotonic()
        jaw = None
        if self.jaw_active:
            try:
                self.owner()
                jaw = self.jaw()
                self.g.move_gripper_m(value=jaw, force=FORCE)
            except Exception as exc:
                raise RuntimeError("joint hold sent, gripper hold FAILED: " + str(exc)) from exc
        return q, jaw, tm


@contextmanager
def hardware():
    from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
    serial = subprocess.check_output(["udevadm","info","-q","property","-p",
                                      "/sys/class/net/can0"], text=True)
    expected = os.environ.get("BALL_CAN_SERIAL")
    if not expected or "ID_SERIAL_SHORT=" + expected not in serial.splitlines():
        raise RuntimeError("wrong can0 USB adapter")
    with ExitStack() as stack:
        raw_lock = os.environ["BALL_RAW_LOCK"]
        if not raw_lock.startswith("piper_raw_can0_") or "/" in raw_lock or not raw_lock.endswith(".lock"):
            raise RuntimeError("invalid shared CAN lock")
        for name in ("piper_policy_can0.lock", raw_lock):
            fd = os.open("/tmp/" + name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = create_agx_arm_config(robot=ArmModel.PIPER, firmeware_version=PiperFW.DEFAULT,
                                      interface="socketcan", channel=CHANNEL)
        r = AgxArmFactory.create_arm(config)
        r.connect()
        stack.callback(r.disconnect)
        g = r.init_effector(r.OPTIONS.EFFECTOR.AGX_GRIPPER)
        yield Arm(r, g)


class Cameras:
    def __init__(self):
        self.frames = (deque(maxlen=6), deque(maxlen=6))
        self.lock = threading.Lock()

    def snapshot(self, stamp):
        with self.lock:
            pairs = [(a,b) for a in self.frames[0] for b in self.frames[1]]
        if not pairs:
            raise RuntimeError("waiting for ob1 and ob2")
        now = time.monotonic()
        # Header stamps and CAN feedback use the upper computer clock.
        pairs = [(a,b) for a,b in pairs if abs(a[0]-b[0]) <= .040
                 and max(abs(stamp-a[0]), abs(stamp-b[0])) <= .100
                 and now-min(a[1],b[1]) < .15]
        if not pairs:
            raise RuntimeError("RGB/CAN timestamps stale or out of sync")
        a,b = min(pairs, key=lambda ab: max(abs(x[0]-stamp) for x in ab))
        return (a[2], b[2]), [a[0], b[0]]

    def __enter__(self):
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        from rclpy.qos import qos_profile_sensor_data
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image
        self.ros = rclpy
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("ball_rtc_upper_" + str(os.getpid()))
        bridge = CvBridge()

        def cb(i, msg):
            t = msg.header.stamp
            rgb = np.ascontiguousarray(bridge.imgmsg_to_cv2(msg, "rgb8"))
            if rgb.shape != IMAGE or rgb.dtype != np.uint8:
                raise ValueError("expected 640x480 RGB8")
            item = (t.sec+t.nanosec*1e-9, time.monotonic(), rgb)
            with self.lock:
                self.frames[i].append(item)

        for i, topic in enumerate(("/ob1/color/image_raw","/ob2/color/image_raw")):
            self.node.create_subscription(Image, topic, lambda msg, j=i: cb(j,msg),
                                          qos_profile_sensor_data)
        self.thread = threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.ros.try_shutdown()
        self.thread.join(timeout=1)
        self.node.destroy_node()
