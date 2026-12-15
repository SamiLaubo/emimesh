"""Tests for the fTetWild stall watch (emimesh.tetwild_watch)."""

import numpy as np
from imagemesh.image import np2pv

from emimesh.extract_surfaces import extract_surface
from emimesh.tetwild_watch import PassLog, tetrahedralize_watched

DX = 10.0


def fake_log(energies, final=None):
    """fTetWild's log lines for passes ending with the given worst energies
    (each pass: a split that makes it worse, then the end value), and a
    postprocessing section if final is given."""
    lines = ["#t = 1000", "max_energy = 1e10"]  # before pass 0: ignored
    for k, e in enumerate(energies):
        lines += [f"//////////////// pass {k} ////////////////", "edge splitting..."]
        lines += [f"#t = {2000 + k}", f"max_energy = {10 * e}"]
        lines += [f"#t = {1000 + k}", f"max_energy = {e}", "filter_energy = 8"]
    if final is not None:
        lines += ["//////////////// postprocessing ////////////////", "#t = 999"]
        lines += [f"max_energy = {final}", "avg_energy = 3.7"]
    return [line + "\n" for line in lines]


def test_pass_log_reads_end_of_pass_and_final():
    log = PassLog()
    done = [log.feed(line) for line in fake_log([50.0, 20.0, 15.0], final=9.4)]
    log.finish()
    assert [k for k in done if k is not None] == [0, 1, 2]
    assert log.passes == [(1000, 50.0), (1001, 20.0), (1002, 15.0)]
    assert log.final == (999, 9.4)


def test_pass_log_stall():
    """Like the s1150_dx200 run: the worst energy improves, then only by less
    than 10 % (19 < 20 but not < 0.9 * 20), so pass 2 stays the best and the
    run stalls 8 passes later. A pass is complete when the next one starts,
    hence the extra pass 11."""
    energies = [100.0, 50.0, 20.0, 19.0, 18.5, 30.0, 18.1, 56.0, 19.5, 18.2, 18.0, 17.0]
    log = PassLog(stall_passes=8, stall_improvement=0.1)
    stalled_at = None
    for line in fake_log(energies):
        k = log.feed(line)
        if k is not None and log.stalled():
            stalled_at = k
            break
    assert log.best() == 2
    assert stalled_at == 10
    assert not PassLog(stall_passes=0).stalled()


def ball_surface():
    z, y, x = np.mgrid[:16, :16, :16]
    img = np.where((x - 7.5) ** 2 + (y - 7.5) ** 2 + (z - 7.5) ** 2 < 5**2, 2, 0)
    return extract_surface(np2pv(img.astype(np.uint32), (DX,) * 3))


def test_watched_run_reads_the_real_log():
    """fTetWild's own log parses (guards against a format change in pytetwild)."""
    mesh, info = tetrahedralize_watched(ball_surface(), edge_length_fac=0.1, num_threads=1)
    assert mesh.n_cells > 0
    # the log counts the tets before fTetWild drops those outside the ball
    assert info["n_tets"] >= mesh.n_cells
    assert np.isfinite(info["max_energy"]) and not info["stalled"]


def test_watched_run_stalls_and_reruns(capsys):
    """stop_energy 3 (the minimum of the AMIPS energy) is never met, and with
    stall_improvement 1 no pass counts as better than pass 0: the run stalls
    after stall_passes passes and is rerun with pass 0 only."""
    mesh, info = tetrahedralize_watched(
        ball_surface(),
        stall_passes=2,
        stall_improvement=1.0,
        stop_energy=3.0,
        edge_length_fac=0.1,
        num_threads=1,
    )
    assert info["stalled"] and info["passes"] == 1
    assert info["n_tets"] >= mesh.n_cells > 0
    assert "fTetWild STALLED" in capsys.readouterr().out
