"""[timing] lines: one per step of a pipeline command, printed to stdout, so the
steps inside one Snakemake rule (which its benchmark: times as a whole) can be
read back from the job's log; benchmarks/ex3_sweep/collect.py does that."""

import re
import time
from contextlib import contextmanager

TIMING_RE = re.compile(r"^\[timing\] (\S+) ([0-9.]+)$")


def report(label, seconds):
    # flush: Slurm block-buffers stdout, and a job killed at its time limit would
    # otherwise lose the lines of the steps it did finish
    print(f"[timing] {label} {seconds:.3f}", flush=True)


@contextmanager
def timed(label):
    """Wall time of the block, reported on exit (not when it raises: a step that
    failed has no time)."""
    t0 = time.perf_counter()
    yield
    report(label, time.perf_counter() - t0)


def parse_timings(text):
    """label -> seconds from the [timing] lines of text; a repeated label is summed,
    every other line ignored."""
    out = {}
    for line in text.splitlines():
        m = TIMING_RE.match(line.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out
