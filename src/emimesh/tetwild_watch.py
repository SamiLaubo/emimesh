"""
fTetWild (pytetwild) with a watch on its optimisation log.

fTetWild optimises in passes and refines the whole mesh every few passes while
its worst element (max AMIPS energy) stays above stop_energy. When the worst
element never gets there, it runs all num_opt_iter passes and the mesh grows
~2.5x per refinement: the s1150_dx200 benchmark ended at 35M tets after 2 h,
while its worst energy stopped improving after ~25 passes at ~500k tets.
pytetwild has no callback, so fTetWild runs in a child process whose log is
read pass by pass; when the worst energy stalls, the child is killed and the
run repeated with the passes up to the best one.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque

import numpy as np
import pytetwild
import pyvista as pv
from imagemesh.simplification import simplify_surface
from imagemesh.tetmesh import TETWILD_DEFAULTS, mark_mesh

# fTetWild's log with quiet=False: a header per optimisation pass, then
# "#t = <tets>" and "max_energy = <worst energy>" after each operation
PASS_RE = re.compile(r"^/+ pass (\d+) /+$")
POST_RE = re.compile(r"^/+ postprocessing /+$")
NT_RE = re.compile(r"^#t = (\d+)$")
ENERGY_RE = re.compile(r"^max_energy = (\S+)$")
# the log level of the runs the regexes were checked against
LOGLEVEL = 2


class PassLog:
    """Tet count and worst energy at the end of each pass of fTetWild's
    optimisation (passes), and after its postprocessing (final), read line by
    line from its log."""

    def __init__(self, stall_passes=8, stall_improvement=0.1):
        self.stall_passes = stall_passes
        self.stall_improvement = stall_improvement
        self.passes = []  # (n_tets, max_energy) at the end of pass k
        self.final = None  # (n_tets, max_energy) after postprocessing
        self._section = None  # None before pass 0, a pass index, or "post"
        self._nt = None
        self._last = None  # latest (n_tets, max_energy) in this section

    def feed(self, line):
        """Read one log line. Returns the index of the pass it completed, or None."""
        line = line.strip()
        m = PASS_RE.match(line)
        if m or POST_RE.match(line):
            done = self._close()
            self._section = int(m.group(1)) if m else "post"
            return done
        if m := NT_RE.match(line):
            self._nt = int(m.group(1))
        elif (m := ENERGY_RE.match(line)) and self._section is not None:
            self._last = (self._nt, float(m.group(1)))
        return None

    def finish(self):
        """End of the log: the last section is the postprocessing, or a pass
        if fTetWild stopped without one."""
        if self._section == "post":
            self.final = self._last
        else:
            self._close()

    def _close(self):
        done = None
        if isinstance(self._section, int) and self._last is not None:
            self.passes.append(self._last)
            done = len(self.passes) - 1
        self._last = None
        return done

    def best(self):
        """The pass with the lowest worst energy, where a later pass only
        counts as better if it improves by more than stall_improvement
        (relative), so that the earlier, smaller mesh wins near-ties."""
        best = 0
        for k, (_, e) in enumerate(self.passes):
            if e < (1 - self.stall_improvement) * self.passes[best][1]:
                best = k
        return best

    def stalled(self):
        """No better pass (see best) in the last stall_passes passes."""
        if self.stall_passes <= 0 or not self.passes:
            return False
        return len(self.passes) - 1 - self.best() >= self.stall_passes


def tetrahedralize_watched(surf, stall_passes=8, stall_improvement=0.1, **kwargs):
    """
    pytetwild.tetrahedralize_pv(surf, **kwargs), stopped early when the worst
    energy stalls (see PassLog.stalled) and then rerun with num_opt_iter set to
    the passes up to the best one. stall_passes=0 lets fTetWild run to its own
    end (stop_energy or num_opt_iter), still reading its log.

    Returns the tet mesh and a dict: passes (run by the returned mesh),
    max_energy and n_tets after fTetWild's postprocessing (nan, -1 if the log
    could not be read; n_tets counts the tets before fTetWild drops those
    outside the surface, which it does unless disable_filtering), stalled
    (True if the first run was stopped).
    """
    kwargs = {**kwargs, "quiet": False, "loglevel": LOGLEVEL}
    stop_energy = kwargs.get("stop_energy", 10.0)
    V = np.asarray(surf.points, dtype=np.float64)
    F = np.asarray(surf.regular_faces, dtype=np.int64)

    log = PassLog(stall_passes, stall_improvement)
    mesh = _run(V, F, kwargs, log)
    stalled = mesh is None
    if stalled:
        best = log.best()
        (n_best, e_best), (n_now, e_now) = log.passes[best], log.passes[-1]
        print(
            "#"
            * 80
            + f"\nfTetWild STALLED: worst energy {e_best:.4g} at pass {best} ({n_best} tets), "
            f"no improvement by more than {stall_improvement:.0%} in the {stall_passes} passes "
            f"since (now {e_now:.4g} at {n_now} tets, stop_energy {stop_energy:g}).\n"
            f"Stopped at pass {len(log.passes) - 1}; rerunning with {best + 1} passes.\n"
            + "#"
            * 80,
            flush=True,
        )
        kwargs["num_opt_iter"] = best + 1
        log = PassLog(stall_passes=0)
        mesh = _run(V, F, kwargs, log)

    n_tets, energy = log.final if log.final is not None else (-1, np.nan)
    if not log.passes:
        # also when fTetWild meets stop_energy before pass 0, which our surfaces never do
        print(
            "WARNING fTetWild: no optimisation pass found in its log (did the log format "
            "change?), so the stall check did not run",
            flush=True,
        )
    elif log.final is None:
        print("WARNING fTetWild: no worst energy after postprocessing in its log", flush=True)
    elif energy <= stop_energy:
        print(
            f"fTetWild: final worst energy {energy:.4g} <= stop_energy {stop_energy:g}, "
            f"quality target met ({len(log.passes)} passes, {n_tets} tets)",
            flush=True,
        )
    else:
        print(
            f"WARNING fTetWild: final worst energy {energy:.4g} > stop_energy {stop_energy:g}, "
            f"quality target NOT met ({len(log.passes)} passes, {n_tets} tets)",
            flush=True,
        )
    info = dict(passes=len(log.passes), max_energy=energy, n_tets=n_tets, stalled=stalled)
    return mesh, info


def mesh_surface_watched(
    surf,
    envelopsize=None,
    simplify_eps=None,
    label_name="label",
    stall_passes=8,
    stall_improvement=0.1,
    **tetwild_kwargs,
):
    """
    imagemesh.tetmesh.mesh_surface with fTetWild run by tetrahedralize_watched:
    simplify surf (simplify_eps, None to skip), tetrahedralize it, label the
    tets. Returns the tet mesh, with fTetWild's passes, final worst energy and
    stall flag as field data, and the simplified surface.
    """
    start = time.time()
    if simplify_eps:
        n = surf.n_points
        surf = simplify_surface(surf, epsilon=simplify_eps)
        print(f"simplified surface: {n} -> {surf.n_points} points", flush=True)

    kwargs = {**TETWILD_DEFAULTS, **tetwild_kwargs}
    if envelopsize is not None:
        diag = np.linalg.norm(np.ptp(surf.points, axis=0))
        kwargs["epsilon"] = envelopsize / diag
    mesh, info = tetrahedralize_watched(surf, stall_passes, stall_improvement, **kwargs)
    mesh = mark_mesh(mesh, surf, label_name=label_name)
    print("meshing finished!", flush=True)
    mesh.field_data["runtime"] = time.time() - start
    mesh.field_data["threads"] = kwargs["num_threads"]
    mesh.field_data["tetwild_passes"] = info["passes"]
    mesh.field_data["tetwild_max_energy"] = info["max_energy"]
    mesh.field_data["tetwild_stalled"] = int(info["stalled"])
    return mesh, surf


def _run(V, F, kwargs, log):
    """fTetWild in a child process, its log fed to log pass by pass. Returns
    the tet mesh, or None if the child was stopped because log.stalled()."""
    tail = deque(maxlen=40)  # for the error message
    with tempfile.TemporaryDirectory() as tmp:
        infile, outfile = os.path.join(tmp, "in.npz"), os.path.join(tmp, "out.npz")
        kw = {k: (float(v) if isinstance(v, np.floating) else v) for k, v in kwargs.items()}
        np.savez(infile, V=V, F=F, kwargs=json.dumps(kw))
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "emimesh.tetwild_watch", infile, outfile],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            tail.append(line)
            k = log.feed(line)
            if k is None:
                continue
            n, e = log.passes[k]
            print(f"fTetWild pass {k}: {n} tets, worst energy {e:.4g}", flush=True)
            if log.stalled():
                proc.kill()
                proc.wait()
                return None
        log.finish()
        if proc.wait() != 0:
            raise RuntimeError(
                f"fTetWild child failed (exit code {proc.returncode}), last output:\n"
                + "".join(tail)
            )
        out = np.load(outfile)
        return pv.UnstructuredGrid({pv.CellType.TETRA: out["T"]}, out["V"])


def _child(infile, outfile):
    """The child process: fTetWild on the surface in infile, tets to outfile."""
    d = np.load(infile)
    kwargs = json.loads(str(d["kwargs"]))
    # vtk_ordering as in pytetwild.tetrahedralize_pv
    V, T = pytetwild.tetrahedralize(d["V"], d["F"], vtk_ordering=True, **kwargs)
    np.savez(outfile, V=V, T=T)


if __name__ == "__main__":
    _child(*sys.argv[1:3])
