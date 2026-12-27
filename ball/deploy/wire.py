"""Ball RTC wire format. RGB8 third, wrist. Little-endian float32 q7."""
import json
import struct
import numpy as np

import os
from pathlib import Path

GPU = os.environ.get("BALL_GPU", "")
UPPER = os.environ.get("BALL_UPPER", "")
PORT = int(os.environ.get("BALL_PORT", "10125"))
SETTINGS = json.loads((Path(__file__).resolve().parents[1] / "profiles.json").read_text())
PROMPT = SETTINGS["prompt"]
MODELS = SETTINGS["models"]
HEADER = struct.Struct("<II")
IMAGE = (480, 640, 3)
NPIX = 480 * 640 * 3


def greeting(model):
    return json.dumps(["PIPER-BALL-RTC/2", model, MODELS[model], SETTINGS["stats_sha256"],
                       PROMPT, "RGB8:ob1,ob2", "absolute:rad,m", 30, 20, 7],
                      sort_keys=True).encode() + b"\n"


def readn(sock, size):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError("inference connection closed")
        view = view[n:]
    return buf


def numbers(x, shape):
    a = np.asarray(x, dtype="<f4")
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("bad Ball array, expected finite " + str(shape))
    return a


def verify_chunk(a, prev):
    a = numbers(a, (20, 7))
    if prev is not None and not np.array_equal(a[:8], prev[10:18]):
        raise ValueError("RTC prefix mismatch")
    return a
