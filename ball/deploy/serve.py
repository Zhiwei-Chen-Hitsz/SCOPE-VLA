"""Ball only. No CAN or robot dependency. Start through serve.sh."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import time

import numpy as np
from wire import (GPU, UPPER, PORT, HEADER, IMAGE, NPIX, MODELS, PROMPT, readn,
                  numbers, greeting, verify_chunk, SETTINGS)

HERE = Path(__file__).resolve().parent
def validate(model):
    import factory
    import openpi.models.pi0 as pi
    ckpt = Path(os.environ["PIPER_MODEL"]).resolve(strict=True)
    if Path(pi.__file__).resolve() != Path(os.environ["BALL_SOURCE"], "openpi/models/pi0.py").resolve():
        raise RuntimeError("wrong openpi source")
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(ckpt/"model.sha256") != MODELS[model]["model_sha256"]:
        raise RuntimeError("wrong checkpoint manifest")
    stats, = (ckpt / "assets").rglob("norm_stats.json")
    if digest(stats) != SETTINGS["stats_sha256"]:
        raise RuntimeError("wrong action normalization")
    print("VERIFIED", model, ckpt, flush=True)
    return factory, ckpt


class Policy:
    def __init__(self, factory, ckpt):
        import jax
        import jax.numpy as jnp
        self.jax, self.jnp = jax, jnp
        self.policy, _ = factory.make_policy(ckpt, PROMPT)
        sample = self.policy._sample_actions

        def capture(*args, **kwargs):
            self.raw = sample(*args, **kwargs)
            return self.raw

        self.policy._sample_actions = capture

    def predict(self, seed, step, q, images, prefix=None):
        pad = np.zeros((1, 20, 32), np.float32)
        if step == 0:
            self.prev = self.prev7 = None
            self.policy._rng = self.jax.random.key(seed)
        if prefix is not None:
            p = len(prefix)
            if p not in (0, 7) or (step == 0 and p):
                raise ValueError("bad dynamic prefix")
            pad[0, :p, :7] = prefix
        elif step:
            pad[0, :8, :7] = self.prev[10:18, :7]
            p = 8
        else:
            p = 0
        self.policy._sample_kwargs.update(rtc_prefix=self.jnp.asarray(pad),
                                          rtc_len=self.jnp.int32(p))
        out = self.policy.infer({"observation/image": images[0],
                                 "observation/wrist_image": images[1],
                                 "observation/state": q, "prompt": PROMPT})
        z = numbers(self.raw[0], (20, 32))
        if p and not np.array_equal(z[:p], pad[0, :p]):
            raise ValueError("normalized prefix mismatch")
        if prefix is not None:
            return np.stack((z[:, :7], numbers(out["actions"], (20,7))))
        self.prev7 = verify_chunk(out["actions"], self.prev7).copy()
        self.prev = z.copy()
        return self.prev7


def session(c, model, policy):
    dynamic = MODELS[model]["schedule"] == "dynamic"
    c.sendall(greeting(model))
    expected = 0
    seed = None
    while True:
        header = readn(c, HEADER.size)
        key, step = HEADER.unpack(header)
        # After a dropped reply the upper computer drains the previous tail.
        # A zero starts a fresh observation and clears the sampler prefix.
        if step not in (0, expected) or (seed is not None and seed != key):
            raise ValueError("out of sequence")
        seed = key
        prefix = None
        if dynamic:
            p = readn(c, 1)[0]
            if p not in (0, 7) or step != expected:
                raise ValueError("invalid prefix or sequence")
            prefix = numbers(np.frombuffer(readn(c, p*28), "<f4").reshape(p,7), (p,7))
        q = numbers(np.frombuffer(readn(c, 28), "<f4"), (7,))
        images = np.frombuffer(readn(c, 2*NPIX), "u1").reshape((2, *IMAGE))
        t = time.monotonic()
        a = policy.predict(seed, step, q, images, prefix)
        c.sendall(header + a.tobytes())
        print(step, "model_ms", round(1000*(time.monotonic()-t), 2), flush=True)
        expected = step + (1 if dynamic else 10)


def tls():
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(HERE/"server.crt", HERE/"server.key")
    return ctx


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("model", choices=MODELS)
    arg.add_argument("--check", action="store_true")
    arg.add_argument("--smoke", action="store_true")
    args = arg.parse_args()
    ctx = tls()
    factory, ckpt = validate(args.model)
    if args.check:
        return
    free = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                   "--format=csv,noheader,nounits"], text=True)
    if int(free.splitlines()[0]) < 23000:
        raise RuntimeError("GPU busy. Leave the existing jobs intact and retry when free.")
    policy = Policy(factory, ckpt)
    dynamic = MODELS[args.model]["schedule"] == "dynamic"
    prefix = np.empty((0, 7), "<f4") if dynamic else None
    for step in ((0, 1, 2) if dynamic else (0, 10, 20)):
        t = time.monotonic()
        result = policy.predict(20261216, step, np.array([0, 1, -1, 0, .5, 0, .06], np.float32),
                       np.zeros((2, *IMAGE), np.uint8), prefix)
        if dynamic:
            if step and not np.array_equal(result[:, :7], previous[:, 7:14]):
                raise ValueError("dynamic prefix mismatch")
            previous = result
            prefix = result[0, 7:14].copy()
        print("WARMUP", step, round(1000*(time.monotonic()-t), 2), "ms")
    if args.smoke:
        return
    if not GPU or not UPPER:
        raise RuntimeError("configure BALL_GPU and BALL_UPPER")
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((GPU, PORT))
        listener.listen(1)
        print("BALL_RTC_READY 30Hz", MODELS[args.model]["schedule"], args.model, GPU, PORT, flush=True)
        while True:
            c, addr = listener.accept()
            with c:
                if addr[0] != UPPER:
                    continue
                c.settimeout(12)
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    with ctx.wrap_socket(c, server_side=True) as stream:
                        session(stream, args.model, policy)
                except (EOFError, OSError, ValueError) as e:
                    print("SESSION_END", e, flush=True)


if __name__ == "__main__":
    main()
