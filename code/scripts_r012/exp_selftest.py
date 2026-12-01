"""R012 runner self-test: OK job, soft-cap job, busy job past its cap (runner kill), failing job."""
import time
import budget12 as B


def run(job):
    t0 = time.process_time()
    if job["kind"] == "fail":
        raise RuntimeError("intended failure")
    while time.process_time() - t0 < job["busy_s"]:
        if job["kind"] == "soft":
            B.check()
        sum(i * i for i in range(20000))
    return dict(id=job["id"], busy=time.process_time() - t0)


def jobs():
    return [dict(id="ok", kind="ok", busy_s=1.0), dict(id="soft", kind="soft", busy_s=30.0, cap_s=4.0),
            dict(id="hard", kind="hard", busy_s=30.0, cap_s=4.0), dict(id="fail", kind="fail", busy_s=0.0),
            dict(id="orphan", kind="hard", busy_s=60.0, cap_s=40.0)]
