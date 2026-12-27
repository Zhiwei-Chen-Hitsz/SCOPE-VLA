"""Offline only. No ROS, CAN, model, sockets or physical output."""
import os
import signal
import threading
import time
from types import SimpleNamespace as NS
import unittest
import numpy as np
from client import Stop, Cancelled, guarded, verify_chunk
from devices import Arm


class Robot:
    mode = 1
    def __init__(self, stop):
        self.sent = []
        self.stop = stop
        self.interrupt = False
        self.stale_jaw = False

    def get_arm_status(self):
        return NS(timestamp=time.time(), msg=NS(ctrl_mode=self.mode, mode_feedback=1,
                  arm_status=0, err_code=0, teach_status=0))

    def get_joint_angles(self):
        return NS(timestamp=time.time(), msg=[.01, .22, -.33, .04, .05, .06])

    def get_driver_states(self, i):
        f = NS(voltage_too_low=False, motor_overheating=False, driver_overcurrent=False,
               driver_overheating=False, collision_status=False, driver_error_status=False,
               stall_status=False, sensor_status=False, driver_enable_status=True)
        return NS(timestamp=time.time(), msg=NS(foc_status=f))

    def get_gripper_status(self):
        if self.stale_jaw:
            return None
        return NS(timestamp=time.time(), msg=NS(value=.042, mode="width",
                  foc_status=self.get_driver_states(1).msg.foc_status))

    def set_motion_mode(self, mode):
        self.sent.append(mode)

    def set_auto_set_motion_mode_enabled(self, auto):
        assert not auto

    def move_j(self, q):
        self.sent.append(q)
        if self.interrupt and q != self.get_joint_angles().msg:
            self.interrupt = False
            os.kill(os.getpid(), signal.SIGINT)

    def move_gripper_m(self, value, force):
        self.sent.append(value)


class Mock:
    def __init__(self, delay=0):
        self.delay = delay
        self.submitted = []
        self.req = None

    def snapshot(self, t):
        return (), [t,t]

    def submit(self, step, q, images):
        self.submitted.append(step)
        self.req = step, time.monotonic()

    def poll(self):
        step, t = self.req
        if step and time.monotonic()-t < self.delay:
            return None
        a = np.zeros((20, 7), "<f4")
        a[:,0] = np.arange(20)+step
        a[:,6] = .042
        return step, a, time.monotonic()


class Tests(unittest.TestCase):
    def setUp(self):
        self.stop = Stop()
        self.prev = signal.signal(signal.SIGINT, self.stop.request)
        self.r = Robot(self.stop)
        self.arm = Arm(self.r, self.r)
        self.log = []

    def tearDown(self):
        signal.signal(signal.SIGINT, self.prev)

    def play(self, net, live=True, seconds=1.08, handoff="wait"):
        return guarded(self.arm, net, net, self.stop,
                       lambda event, **d:self.log.append((event, d)), live, seconds, handoff)

    def test_handoff(self):
        net = Mock(.03)
        self.play(net)
        sends = [d for e,d in self.log if e=="send"]
        self.assertEqual([d["index"] for d in sends[:21]], list(range(18))+[8,9,10])
        self.assertEqual([d["target"][0] for d in sends], list(range(len(sends))))
        self.assertEqual(net.submitted[:3], [0,10,20])
        self.assertEqual(self.r.sent[-2:], [self.r.get_joint_angles().msg,.042])

    def test_stale_drop(self):
        net = Mock(.35)
        self.play(net, seconds=.81, handoff="drop")
        self.assertEqual(net.submitted[:3], [0,10,0])
        self.assertTrue(any(e=="response" and d["dropped"] for e,d in self.log))

    def test_interrupt_blocked_response(self):
        th = threading.Timer(.48, lambda: os.kill(os.getpid(),signal.SIGINT))
        th.start()
        with self.assertRaises(Cancelled):
            self.play(Mock(3))
        th.join()
        self.assertEqual(self.log[-1][0], "hold_sent")
        print("signal to mock hold ms", self.log[-1][1]["signal_to_joint_ms"])
        self.assertEqual(self.r.sent[-2:], [self.r.get_joint_angles().msg,.042])

    def test_stop_mid_send(self):
        self.r.interrupt = True
        with self.assertRaises(Cancelled):
            self.play(Mock())
        # The first gripper command never ran. Do not activate it on exit.
        self.assertEqual(self.r.sent[-1], self.r.get_joint_angles().msg)
        self.assertEqual(len(self.r.sent), 4)
        self.assertFalse(self.arm.jaw_active)

    def test_stop_mid_send_after_jaw_takeover(self):
        self.arm.jaw_active = True
        self.r.interrupt = True
        with self.assertRaises(Cancelled):
            self.play(Mock())
        self.assertEqual(self.r.sent[-2:], [self.r.get_joint_angles().msg,.042])
        self.assertEqual(len(self.r.sent), 6)

    def test_late_wait(self):
        net = Mock(.33)
        self.play(net, seconds=.73)
        indices = [d["index"] for e,d in self.log if e == "send"]
        self.assertEqual(indices[:19], list(range(18))+[8])
        self.assertTrue(any(e=="missed_switch" for e,d in self.log))
        self.assertNotIn(18, indices)

    def test_bad_packet(self):
        net = Mock()
        net.poll = lambda: (0, np.full((20,7), np.nan), time.monotonic())
        with self.assertRaises(ValueError):
            self.play(net)
        self.assertEqual(self.r.sent, ["j"] + [self.r.get_joint_angles().msg]*2)

    def test_transport_failure(self):
        net = Mock()
        def closed():
            raise EOFError("lost service")
        net.poll = closed
        with self.assertRaises(EOFError):
            self.play(net)
        self.assertEqual(self.r.sent, ["j"] + [self.r.get_joint_angles().msg]*2)

    def test_preview(self):
        self.play(Mock(), live=False, seconds=.05)
        self.assertEqual(self.r.sent, [])

    def test_hold_without_jaw(self):
        self.arm.jaw_active = True
        self.r.stale_jaw = True
        with self.assertRaises(RuntimeError):
            self.arm.hold()
        self.assertEqual(self.r.sent, [self.r.get_joint_angles().msg])

    def test_manual(self):
        self.r.mode = 2
        with self.assertRaises(RuntimeError):
            self.arm.hold()
        self.assertEqual(self.r.sent, [])

    def test_raw(self):
        q = np.array([.8, 2, -1, .3, .4, .5, .084], "<f4")
        self.arm.send(q, self.stop)
        self.assertEqual(self.r.sent, [q[:6].tolist(),float(q[6])])

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            verify_chunk(np.ones((20,7)), np.zeros((20,7)))
        with self.assertRaises(ValueError):
            verify_chunk(np.full((20,7),np.nan), None)


if __name__ == "__main__":
    unittest.main()
