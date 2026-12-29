"""No ROS, sockets, SDK, CAN or hardware."""
import argparse
import signal
import threading
import unittest
import os
import time
import numpy as np
from ball_profiles import PREFERRED, add_model_argument
from client import Cancelled, Stop, guarded
from test_control import Robot, Mock
from devices import Arm
from wire import MODELS, greeting
from rtc_scheduler import RTCChunkScheduler


class Link(Mock):
    def submit_dynamic(self, step, q, images, prefix):
        self.prefix = prefix
        self.submit(step, q, images)

    def poll(self):
        step, issued = self.req
        if step and time.monotonic() - issued < self.delay:
            return None
        start = 0 if self.prefix is None else self.prefix[0, 0]
        a = np.zeros((20, 7), "<f4")
        a[:, 0] = np.arange(20) + start
        a[:, 6] = .042
        return step, np.stack([a, a]), time.monotonic()


class Dynamic(unittest.TestCase):
    def setUp(self):
        self.stop = Stop()
        self.old = signal.signal(signal.SIGINT, self.stop.request)
        self.robot = Robot(self.stop)
        self.events = []

    def tearDown(self):
        signal.signal(signal.SIGINT, self.old)

    def play(self, net, live):
        return guarded(Arm(self.robot, self.robot), net, net, self.stop,
                       lambda event, **d: self.events.append((event,d)), live, .92, "dynamic")

    def test_profiles(self):
        self.assertEqual(set(MODELS), {"N", "L-7D", "D-Fixed", "R20All-Ref"})
        self.assertEqual(len({greeting(k) for k in MODELS}), 4)
        self.assertEqual({k for k in MODELS if MODELS[k]["schedule"] == "dynamic"}, {"N","L-7D"})

    def test_profile_selection(self):
        parser = argparse.ArgumentParser()
        add_model_argument(parser)
        self.assertEqual(parser.parse_args([]).model, "R20All-Ref")
        self.assertEqual(set(PREFERRED), {"R20All-Ref", "D-Fixed"})
        for name, profile in MODELS.items():
            self.assertEqual(parser.parse_args([name]).model, name)
            if name in PREFERRED:
                self.assertEqual((profile["schedule"], profile["replan"], profile["prefix"]),
                                 ("fixed", 10, 8))
                self.assertEqual(profile["pad_noise"], name == "R20All-Ref")

    def test_normal(self):
        self.play(Link(.03), False)
        sends = [d for e,d in self.events if e == "preview"]
        self.assertEqual([x["target"][0] for x in sends], list(range(len(sends))))
        self.assertEqual([x["index"] for x in sends[:16]], list(range(14))+[7,8])
        self.assertEqual([x["prefix"] for e,x in self.events if e == "request"][:3], [0,7,7])
        self.assertFalse(self.robot.sent)

    def test_late(self):
        b = RTCChunkScheduler(13, 7)
        a = np.zeros((20, 7), "<f4")
        b.commit_inference_result(b.prepare_inference_request(True), a, a, 0)
        for _ in range(7):
            b.pop_next()
        req = b.prepare_inference_request(True)
        self.assertEqual(req.prefix_len, 7)
        for _ in range(8):
            b.pop_next()
        self.assertFalse(b.commit_inference_result(req, a, a, 1))
        for _ in range(5):
            self.assertIsNone(b.prepare_inference_request(True))
            self.assertEqual(b.pop_next()[1], 0)
        self.assertEqual(b.prepare_inference_request(True).prefix_len, 0)

    def test_interrupt(self):
        worker = threading.Timer(.42, lambda: os.kill(os.getpid(), signal.SIGINT))
        worker.start()
        try:
            with self.assertRaises(Cancelled):
                self.play(Link(3), True)
        finally:
            worker.cancel()
            worker.join()
        self.assertEqual(self.events[-1][0], "hold_sent")
        self.assertEqual(self.robot.sent[-2:], [self.robot.get_joint_angles().msg, .042])


if __name__ == "__main__":
    unittest.main()
