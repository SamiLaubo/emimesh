"""skeleton_vertices_voxels should read .cache/skeletons/ before asking CAVE.

The cache already exists and is already populated: scripts/find_neuron_pairs.py
writes one <root_id>.npy per cell, in NANOMETRES, while ranking pairs. The
download path queried CAVE again for the same skeletons, so a CAVE outage broke
downloads for cells whose skeletons were already on disk. Observed 2026-12-09:
the materialize service returned 503 and skeletoncache 500 for every skeleton
version, with 399 skeletons sitting in .cache/skeletons/.
"""
import numpy as np
import pytest

from emimesh import cave_query

CELL = 864691135725475243
RESOLUTION = [4.0, 4.0, 40.0]
VERTICES_NM = np.array([[400.0, 800.0, 4000.0], [800.0, 1600.0, 8000.0]])


class _Info:
    def viewer_resolution(self):
        return RESOLUTION


class _ExplodingSkeleton:
    def get_skeleton(self, *a, **k):
        raise AssertionError("CAVE was queried for a skeleton that is cached")


class _Client:
    """Stands in for CAVEclient: info works, the skeleton service is down."""
    def __init__(self, *a, **k):
        self.info = _Info()
        self.skeleton = _ExplodingSkeleton()


def _cache_file(tmp_path, cell_id=CELL):
    d = tmp_path / ".cache" / "skeletons"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{int(cell_id)}.npy"


def test_cached_skeleton_is_used_without_querying_cave(tmp_path, monkeypatch):
    np.save(_cache_file(tmp_path), VERTICES_NM)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cave_query, "CAVEclient", _Client)

    got = cave_query.skeleton_vertices_voxels(CELL)

    # cache holds nm; the function returns viewer voxels
    np.testing.assert_allclose(got, VERTICES_NM / np.array(RESOLUTION))


def test_cache_miss_queries_cave_and_writes_nanometres(tmp_path, monkeypatch):
    class _WorkingSkeleton:
        def get_skeleton(self, cell_id, output_format=None):
            return {"vertices": VERTICES_NM}

    class _WorkingClient(_Client):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.skeleton = _WorkingSkeleton()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cave_query, "CAVEclient", _WorkingClient)

    got = cave_query.skeleton_vertices_voxels(CELL)
    np.testing.assert_allclose(got, VERTICES_NM / np.array(RESOLUTION))

    # written in nm, so scripts/find_neuron_pairs.py reads back what it writes
    written = np.load(_cache_file(tmp_path))
    np.testing.assert_allclose(written, VERTICES_NM)


def test_second_call_is_served_from_the_cache_the_first_call_wrote(tmp_path, monkeypatch):
    calls = []

    class _CountingSkeleton:
        def get_skeleton(self, cell_id, output_format=None):
            calls.append(cell_id)
            return {"vertices": VERTICES_NM}

    class _CountingClient(_Client):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.skeleton = _CountingSkeleton()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cave_query, "CAVEclient", _CountingClient)

    cave_query.skeleton_vertices_voxels(CELL)
    cave_query.skeleton_vertices_voxels(CELL)

    assert calls == [CELL], f"expected one CAVE query, got {len(calls)}"
