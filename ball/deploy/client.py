"""Single-writer RTC actor for the upper computer. Defaults to read-only."""
import argparse
import hashlib
import json
from pathlib import Path
import queue
import signal
import socket
import ssl
import sys
import threading
import time
import os

import numpy as np
from wire import GPU, PORT, HEADER, MODELS, greeting, readn, verify_chunk
from devices import hardware, Cameras
from wire import numbers
from oli_scheduler import OliRTCChunkScheduler

HERE = Path(__file__).resolve().parent
DT = 1/30
CERT = os.environ.get("BALL_CERT_SHA256")


class Cancelled(Exception):
    pass


class Stop:
    requested = None

    def install(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self.request)

    def request(self, *_):
        # No exception, locks or SDK calls inside a signal handler.
        if self.requested is None:
            self.requested = time.monotonic()

    def check(self):
        if self.requested is not None:
            raise Cancelled()

    def sleep(self, seconds):
        deadline = time.monotonic() + seconds
        while True:
            self.check()
            left = deadline - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(.002, left))


class Link:
    """One synchronous request in a dedicated thread. Never has access to CAN."""
    def __init__(self, model, seed):
        self.dynamic = MODELS[model]["schedule"] == "dynamic"
        if not GPU:
            raise RuntimeError("configure BALL_GPU")
        cert = HERE/"server.crt"
        if hashlib.sha256(cert.read_bytes()).hexdigest() != CERT:
            raise RuntimeError("unexpected Ball server certificate")
        ctx = ssl.create_default_context(cafile=str(cert))
        s = socket.create_connection((GPU, PORT), timeout=3)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = ctx.wrap_socket(s, server_hostname=GPU)
        hello = greeting(model)
        if readn(self.sock, len(hello)) != hello:
            self.sock.close()
            raise RuntimeError("wrong model, stats or protocol")
        self.seed = seed
        self.todo = queue.SimpleQueue()
        self.done = queue.SimpleQueue()
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        try:
            while True:
                item = self.todo.get()
                if item is None:
                    return
                step, q, images, prefix = item
                header = HEADER.pack(self.seed, step)
                extra = b""
                if self.dynamic:
                    extra = b"\x00" if prefix is None else b"\x07" + numbers(prefix, (7,7)).tobytes()
                self.sock.sendall(header + extra + numbers(q, (7,)).tobytes())
                if len(images) != 2:
                    raise ValueError("need two cameras")
                for image in images:
                    if image.shape != (480,640,3) or image.dtype != np.uint8:
                        raise ValueError("invalid RGB camera frame")
                    self.sock.sendall(memoryview(image).cast("B"))
                buf = readn(self.sock, HEADER.size + (1120 if self.dynamic else 560))
                if buf[:HEADER.size] != header:
                    raise ValueError("stale response")
                a = np.frombuffer(buf, "<f4", offset=HEADER.size).reshape((2,20,7) if self.dynamic else (20,7))
                self.done.put((step, a, time.monotonic()))
        except Exception as exc:
            self.done.put(exc)

    def submit(self, step, q, images):
        self.todo.put((step, q.copy(), images, None))

    def submit_dynamic(self, step, q, images, prefix):
        self.todo.put((step, q.copy(), images, prefix))

    def poll(self):
        try:
            result = self.done.get_nowait()
        except queue.Empty:
            return None
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        self.todo.put(None)
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.worker.join(0.2)
        self.sock.close()


class Journal:
    def __init__(self, model, mode):
        root = HERE.parent/"logs"
        root.mkdir(exist_ok=True)
        self.path = root / (time.strftime("%Y%m%d_%H%M%S")+"_"+model+"_"+mode+f"_{os.getpid()}.jsonl")
        self.out = self.path.open("x", encoding="utf8")
        self.q = queue.SimpleQueue()
        self.err = None
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()
        self("session", model=model, mode=mode, manifest=MODELS[model], hz=30, prefix=MODELS[model]["prefix"], replan=MODELS[model]["replan"])
        print("LOG", self.path, flush=True)

    def __call__(self, kind, **data):
        self.q.put(dict(event=kind, t=time.monotonic(), **data))

    def write(self):
        try:
            with self.out as f:
                while True:
                    x = self.q.get()
                    if x is None:
                        return
                    print(json.dumps(x, allow_nan=False), file=f, flush=True)
        except Exception as error:
            self.err = error

    def close(self):
        self.q.put(None)
        self.thread.join(2)
        if self.err:
            raise self.err


def ready(arm, cam, stop):
    end = time.monotonic()+6
    while True:
        stop.check()
        try:
            q, t = arm.sample()
            images, stamps = cam.snapshot(t)
            status = arm.status()
            print("ctrl", int(status.ctrl_mode), "teach", int(status.teach_status),
                  "enabled", arm.enabled(), "q7", q.tolist(),
                  "image offsets ms", [round(1000*(s-t),1) for s in stamps],
                  "RGB std", [round(float(x.std()),1) for x in images])
            return
        except RuntimeError:
            if time.monotonic() >= end:
                raise
            stop.sleep(.04)


def playback(arm, cam, net, stop, log, live, seconds, handoff="wait"):
    # The only clock is the count of actually dispatched ticks. At a missed
    # switch, finish the still-valid old tail, discard the late block and
    # request a new prefix-free chunk. Never insert a late prefix.
    step = 0
    active = None
    pending = None
    ticket = None
    misses = 0
    waiting = False
    start = None
    due = time.monotonic()
    while True:
        stop.sleep(due-time.monotonic())
        now = time.monotonic()
        if start is not None and seconds and now-start >= seconds:
            return step, misses
        if getattr(log, "err", None):
            raise log.err
        if active is not None and now-due > DT:
            raise RuntimeError("actor missed a control period")
        q, stamp = arm.sample()
        images, timestamps = cam.snapshot(stamp)
        if ticket is not None:
            response = net.poll()
            if response is not None:
                remote, a, received = response
                req_step, remote_step, sent = ticket
                if remote != remote_step:
                    raise ValueError("response does not match current request")
                a = verify_chunk(a, active)
                k = step - req_step
                late = k > 8
                log("response", step=step, request=req_step, server_step=remote,
                    ms=(received-sent)*1000, dropped=late, raw=a.tolist())
                if not late:
                    pending = a
                ticket = None
            elif now-ticket[2] > 1:
                raise TimeoutError("no fresh inference response")

        if active is None:
            if pending is None:
                if ticket is None:
                    stop.check()
                    ticket = step, 0, time.monotonic()
                    net.submit(0, q, images)
                    log("request", step=step, server_step=0, stamps=timestamps, q=q.tolist())
                stop.sleep(.001)
                continue
            active, pending, index, server_step = pending, None, 0, 0
            due = time.monotonic()
            if start is None:
                start = due
        elif index == 18:
            if pending is None:
                if not waiting:
                    misses += 1
                    log("missed_switch", step=step, policy=handoff)
                if handoff == "wait":
                    # Freeze dispatch at k=P. No old suffix is issued, no
                    # stale replay, and no burst of catch-up commands.
                    waiting = True
                    due = time.monotonic()
                    stop.sleep(.001)
                    continue
            else:
                active, pending, index = pending, None, 8
                if waiting:
                    due = time.monotonic()
                    waiting = False
        if index == 10:
            server_step += 10
            stop.check()
            ticket = step, server_step, time.monotonic()
            net.submit(server_step, q, images)
            log("request", step=step, server_step=server_step, stamps=timestamps, q=q.tolist())
        target = active[index]
        stop.check()
        if live:
            arm.send(target, stop)
        log("send" if live else "preview", step=step, index=index,
            target=target.tolist(), feedback=q.tolist())
        step += 1
        index += 1
        due += DT
        if index == 20:
            # Don't carry a stale request into a new session. Refill only after
            # the old reply has been consumed and verified against the old chunk.
            stop.sleep(due-time.monotonic())
            if live:
                arm.hold()
            if ticket is not None:
                while True:
                    stop.check()
                    arm.sample()
                    response = net.poll()
                    if response is not None:
                        remote, a, received = response
                        if remote != ticket[1]:
                            raise ValueError("late reply ID")
                        verify_chunk(a, active)
                        log("response", step=step, request=ticket[0], server_step=remote,
                            ms=1000*(received-ticket[2]), dropped=True, raw=a.tolist())
                        ticket = None
                        break
                    if time.monotonic()-ticket[2] > 1:
                        raise TimeoutError("inference timeout at refill")
                    stop.sleep(.002)
            active = pending = None
            log("refill", step=step)
            due = time.monotonic()


def dynamic_playback(arm, cam, net, stop, log, live, seconds):
    """Run the same 13-remaining/7-prefix scheduler as Y, one CAN writer."""
    buf = OliRTCChunkScheduler(13, 7)
    sent = sequence = dropped = 0
    ticket = start = None
    due = time.monotonic()
    while True:
        stop.check()
        now = time.monotonic()
        if start is not None and seconds and now - start >= seconds:
            return sent, dropped
        if getattr(log, "err", None):
            raise log.err
        if ticket is not None:
            seq, request, requested = ticket
            result = net.poll()
            if result is not None:
                remote, batch, received = result
                norm, raw = numbers(batch, (2, 20, 7))
                p = request.prefix_len
                if remote != seq or (p and (
                    not np.array_equal(norm[:p], request.prefix_actions)
                    or not np.array_equal(raw[:p], request.prefix_processed_actions)
                )):
                    raise ValueError("RTC request or prefix mismatch")
                ok = buf.commit_inference_result(request, norm, raw, seq)
                dropped += int(not ok)
                log("response", step=sent, request=seq, ms=(received-requested)*1000,
                    dropped=not ok, reason=buf.last_commit_debug()["reason"], raw=raw.tolist())
                ticket = None
            elif now - requested > 1:
                raise TimeoutError("no fresh inference response")

        req = buf.prepare_inference_request(True)
        if req is not None:
            q, stamp = arm.sample()
            images, stamps = cam.snapshot(stamp)
            stop.check()
            ticket = sequence, req, time.monotonic()
            net.submit_dynamic(sequence, q, images, req.prefix_actions)
            log("request", step=sent, request=sequence, prefix=req.prefix_len,
                index=req.active_index_at_request, stamps=stamps, q=q.tolist())
            sequence += 1

        now = time.monotonic()
        if now < due:
            stop.sleep(min(.005, due-now))
            continue
        if start is not None and now-due > DT:
            raise RuntimeError("actor missed a control period")
        target, chunk = buf.pop_next()
        if target is None:
            # Do not replay an expired action. Leave the current SDK target in place.
            if start is not None:
                arm.sample()
                log("empty", step=sent)
                due = now + DT
            else:
                stop.sleep(.002)
            continue
        if start is None:
            start = due = now
        q, _ = arm.sample()
        stop.check()
        if live:
            arm.send(target, stop)
        log("send" if live else "preview", step=sent, chunk=chunk, index=buf.active_index-1,
            target=target.tolist(), feedback=q.tolist())
        sent += 1
        due = max(due + DT, time.monotonic())



def guarded(arm, cam, net, stop, log, live, seconds, handoff="wait"):
    try:
        if live:
            stop.check()
            arm.acquire(stop)
            stop.check()
            arm.hold()
        if handoff == "dynamic":
            return dynamic_playback(arm, cam, net, stop, log, live, seconds)
        return playback(arm, cam, net, stop, log, live, seconds, handoff)
    finally:
        # This runs before any network/ROS/recording cleanup, even on faults.
        if arm.owns:
            try:
                q, jaw, tm = arm.hold()
            except Exception as exc:
                log("HOLD_FAILED", reason=str(exc))
                raise RuntimeError("HOLD FAILED, check robot immediately: " + str(exc)) from exc
            delay = None if stop.requested is None else (tm-stop.requested)*1000
            log("hold_sent", measured=q, jaw=jaw, signal_to_joint_ms=delay)
            print("HOLD sent using measured feedback, no release. Joint send delay ms:", delay)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS, default="N", nargs="?")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true", help="take control and move")
    group.add_argument("--check-io", action="store_true", help="read only, no model")
    p.add_argument("--seconds", type=float, help="default unlimited in execution, 10 in preview")
    p.add_argument("--seed", type=int, default=20261216)
    args = p.parse_args()
    args.handoff = "dynamic" if MODELS[args.model]["schedule"] == "dynamic" else "wait"
    seconds = (0 if args.execute else 10) if args.seconds is None else args.seconds
    if not math_is_duration(seconds) or not 0 <= args.seed < 2**32:
        p.error("invalid seconds or seed")
    stop = Stop()
    stop.install()
    mode = "execute" if args.execute else "read-only"
    print("BALL 30Hz", args.model, mode, args.handoff, "Ctrl+C = measured pose hold when controlling")
    with Cameras() as cam, hardware() as arm:
        ready(arm, cam, stop)
        if args.check_io:
            for _ in range(90):
                stop.sleep(DT)
                q, t = arm.sample()
                cam.snapshot(t)
            print("IO_OK 90 synchronized samples, no control")
            return
        if args.execute:
            print("Check work area and hardware protection. Explicit CAN takeover, unfiltered absolute targets.")
        log = Journal(args.model, mode)
        net = None
        try:
            net = Link(args.model, args.seed)
            log("connected", seed=args.seed, handoff=args.handoff)
            steps, misses = guarded(arm, cam, net, stop, log, args.execute, seconds, args.handoff)
            print("steps", steps, "missed switches", misses)
        finally:
            if net is not None:
                net.close()
            log.close()


def math_is_duration(value):
    return np.isfinite(value) and value >= 0


if __name__ == "__main__":
    try:
        main()
    except Cancelled:
        print("Stopped by operator")
        sys.exit(130)
