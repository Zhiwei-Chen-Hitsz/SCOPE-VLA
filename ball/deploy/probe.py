"""TLS end-to-end test with synthetic observations only. Never open CAN or ROS."""
import argparse
import time
import numpy as np
from ball_profiles import add_model_argument
from client import Link
from wire import MODELS, IMAGE, verify_chunk, numbers


def probe(name):
    dynamic = MODELS[name]["schedule"] == "dynamic"
    q = np.array([0, 1, -1, 0, .5, 0, .06], "<f4")
    images = [np.zeros(IMAGE, np.uint8) for _ in range(2)]
    link = Link(name, 20261216)
    prev = None
    try:
        for seq in range(4):
            start = time.monotonic()
            step = seq if dynamic else 10*seq
            if dynamic:
                prefix = None if prev is None else prev[0, 7:14]
                link.submit_dynamic(step, q, images, prefix)
            else:
                link.submit(step, q, images)
            while True:
                reply = link.poll()
                if reply is not None:
                    break
                if time.monotonic()-start > 4:
                    raise TimeoutError("probe timeout")
                time.sleep(.001)
            received_step, batch, when = reply
            if step != received_step:
                raise ValueError("sequence mismatch")
            if dynamic:
                numbers(batch, (2, 20, 7))
                if prev is not None and not np.array_equal(batch[:, :7], prev[:, 7:14]):
                    raise ValueError("dynamic prefix mismatch")
            else:
                verify_chunk(batch, prev)
            prev = batch.copy()
            print(name, step, round(1000*(when-start), 2), "ms")
    finally:
        link.close()
    print("PROBE_OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_model_argument(parser)
    probe(parser.parse_args().model)
