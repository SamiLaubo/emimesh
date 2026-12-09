"""The block-wise masked download wired into download_cloudvolume and the
client, run against a real CloudVolume on a local file:// precomputed volume.

No network: CloudVolume.from_numpy writes a segmentation volume into tmp_path,
and everything else - the coord_resolution floor, label= masking, the chunk
grid, bounds checks - is CloudVolume's own code. The whole-box download is the
reference; the block-wise one must equal it byte for byte.
"""

import hashlib
import re
import sys

import numpy as np
import pytest

from emimesh.download_blocks import chunk_boxes_nm
from emimesh.download_data import download_cloudvolume
from emimesh.raw_cache import raw_cache_key

# two real minnie65 root ids: the default pair of config_files/neuron_pair.yml
PAIR = [864691135725475243, 864691135976964931]

# mip 0 of the local volume is (16, 16, 40) nm and the bbox is given in viewer
# voxels of (4, 4, 40) nm, as for MICrONS: factor (4, 4, 1).
MIP_RES = (16, 16, 40)
VIEWER_RES = (4, 4, 40)
# x 26/4 = 6.5 and 133/4 = 33.25, y 30/4 = 7.5 and 141/4 = 35.25: all four
# corners are floored, to mip voxels (6, 7, 3) - (33, 35, 17). With 8^3 chunks
# the last block is 1 voxel thick in x (32..33) and in z (16..17) when the
# grid starts at 0.
VIEWER_BBOX = ((26, 30, 3), (133, 141, 17))


def segmentation():
    rng = np.random.default_rng(0)
    S = np.zeros((50, 40, 30), np.uint64)
    S[rng.random(S.shape) < 0.05] = 999  # a neighbouring cell, never asked for
    S[8:30, 6:20, 4:22] = PAIR[0]
    S[28:40, 22:33, 10:25] = PAIR[1]
    return S


def local_volume(tmp_path, monkeypatch, offset=(0, 0, 0)):
    """A file:// segmentation volume. CloudVolume is wrapped to force
    parallel=1 (download_cloudvolume asks for 8 worker processes, which a test
    must not spawn) and cache=False (nothing written to ~/.cloudvolume);
    neither changes what a download returns."""
    import cloudvolume

    real = cloudvolume.CloudVolume
    path = "file://" + str(tmp_path / "vol")
    real.from_numpy(
        segmentation(),
        vol_path=path,
        resolution=MIP_RES,
        voxel_offset=offset,
        chunk_size=(8, 8, 8),
        layer_type="segmentation",
    )
    monkeypatch.setattr(
        cloudvolume, "CloudVolume", lambda *a, **k: real(*a, **{**k, "parallel": 1, "cache": False})
    )
    return path


def bbox():
    from cloudvolume import Bbox

    return Bbox(*VIEWER_BBOX)


def download(path, cell_ids=PAIR, surrounding=False, **kwargs):
    return download_cloudvolume(
        path,
        0,
        None,
        None,
        position_resolution=VIEWER_RES,
        cell_ids_bbox_surrounding=(cell_ids, bbox(), surrounding),
        **kwargs,
    )


############################################################################################
### download_cloudvolume
############################################################################################


@pytest.mark.parametrize("offset", [(0, 0, 0), (3, 5, 2)])
@pytest.mark.parametrize("block_chunks", [1, 2])
def test_blockwise_download_equals_the_wholebox_download(
    tmp_path, monkeypatch, offset, block_chunks
):
    """Review Focus 1, end to end: same box, same voxels, same dtype - with
    the grid at 0 and shifted by a voxel_offset, with 1-voxel-thick blocks."""
    path = local_volume(tmp_path, monkeypatch, offset)
    whole, res_whole = download(path)
    blocks, res_blocks = download(path, block_chunks=block_chunks)
    assert blocks.shape == whole.shape == (27, 28, 14)
    assert blocks.dtype == whole.dtype
    np.testing.assert_array_equal(blocks, whole)
    assert list(res_blocks) == list(res_whole)


def test_block_path_returns_the_same_origin(tmp_path, monkeypatch):
    path = local_volume(tmp_path, monkeypatch)
    _, _, origin_whole = download(path, return_origin=True)
    _, _, origin_blocks = download(path, return_origin=True, block_chunks=1)
    np.testing.assert_array_equal(origin_blocks, origin_whole)


def test_block_path_fills_the_given_memmap(tmp_path, monkeypatch):
    """The image is file-backed page cache, not anonymous memory: that is
    what keeps the download's peak at one block. The file is unnamed, so once
    the image is released nothing is left in memmap_dir."""
    import gc

    path = local_volume(tmp_path, monkeypatch)
    mmdir = tmp_path / "mm"
    mmdir.mkdir()
    img, _ = download(path, block_chunks=1, memmap_dir=str(mmdir))
    assert isinstance(img, np.memmap)
    del img
    gc.collect()
    assert list(mmdir.iterdir()) == []


def test_block_chunks_is_refused_for_a_surrounding_download(tmp_path, monkeypatch):
    """surrounding=True keeps its whole-box download (out of scope). Asking
    for blocks there must not be silently ignored."""
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="block_chunks"):
        download(path, surrounding=True, block_chunks=1)


def test_a_missing_cell_still_names_its_root_id(tmp_path, monkeypatch):
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="12345"):
        download(path, cell_ids=[PAIR[0], 12345], block_chunks=1)


############################################################################################
### the client: memmap lifecycle and the written raw.vti
############################################################################################


def run_client(tmp_path, monkeypatch, path, *extra, cell_ids=PAIR, name="raw"):
    from emimesh.clients import download_data as client

    monkeypatch.setattr(client, "get_cell_pair_info", lambda **kw: (cell_ids, bbox()))
    out = tmp_path / name / "raw.vti"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "emi-download-data",
            "--cloudpath", path,
            "--mip", "0",
            "--position_resolution", "4-4-40",
            "--cell_ids", str(PAIR[0]),
            "--cell_ids", str(PAIR[1]),
            "--output", str(out),
            *extra,
        ],
    )
    client.main()
    return out


def stray_files(out):
    """Anything in the output directory besides the two outputs: a leftover
    memmap file would show up here, whatever it is called."""
    return {p.name for p in out.parent.iterdir()} - {"raw.vti", "raw_label_map.yml"}


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def test_client_block_download_writes_the_same_raw_vti(tmp_path, monkeypatch):
    """The offline analogue of the plan's Step 10 gate: byte-identical file."""
    path = local_volume(tmp_path, monkeypatch)
    whole = run_client(tmp_path, monkeypatch, path, name="whole")
    blocks = run_client(tmp_path, monkeypatch, path, "--block_chunks", "1", name="blocks")
    assert md5(blocks) == md5(whole)


def test_client_leaves_no_memmap_behind(tmp_path, monkeypatch):
    """Review Focus 5, success path."""
    path = local_volume(tmp_path, monkeypatch)
    out = run_client(tmp_path, monkeypatch, path, "--block_chunks", "1")
    assert out.exists()
    assert stray_files(out) == set()


def test_client_writes_the_vti_from_the_memmap(tmp_path, monkeypatch):
    """The memmap is really used: it is what np2pv gets."""
    from emimesh.clients import download_data as client

    seen = {}
    real_np2pv = client.np2pv

    def recording(img, res):
        seen["memmap"] = isinstance(img, np.memmap)
        return real_np2pv(img, res)

    monkeypatch.setattr(client, "np2pv", recording)
    path = local_volume(tmp_path, monkeypatch)
    run_client(tmp_path, monkeypatch, path, "--block_chunks", "1")
    assert seen == {"memmap": True}


def test_memmap_is_removed_when_the_vti_write_fails(tmp_path, monkeypatch):
    """Review Focus 5, failure after the download."""
    from emimesh.clients import download_data as client

    def broken(img, res):
        raise RuntimeError("disk full")

    monkeypatch.setattr(client, "np2pv", broken)
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="disk full"):
        run_client(tmp_path, monkeypatch, path, "--block_chunks", "1")
    assert stray_files(tmp_path / "raw" / "raw.vti") == set()


def test_memmap_is_removed_when_the_download_fails(tmp_path, monkeypatch):
    """Review Focus 5, failure during the download: a cell not in the box."""
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="12345"):
        run_client(tmp_path, monkeypatch, path, "--block_chunks", "1", cell_ids=[PAIR[0], 12345])
    assert stray_files(tmp_path / "raw" / "raw.vti") == set()


def test_two_runs_on_one_output_do_not_share_a_memmap(tmp_path, monkeypatch):
    """Final review, Important 1. results/ is shared across worktrees, so two
    runs can write one raw cache entry at once. Here the second run starts and
    finishes while the first is part-way through its blocks; with one fixed
    memmap name the second truncates and rewrites the first's image under it.
    Each run must have storage of its own, and both must write the right file."""
    import cloudvolume

    path = local_volume(tmp_path, monkeypatch)
    reference = run_client(tmp_path, monkeypatch, path, "--block_chunks", "1", name="reference")

    wrapped = cloudvolume.CloudVolume  # local_volume's parallel=1 wrapper
    calls = []

    def counting(*a, **k):
        vol = wrapped(*a, **k)
        download = vol.download

        def counted(*da, **dk):
            calls.append(1)
            # call 40: past the blocks at x < 16, so the first run has already
            # written cell 1 voxels when the second run starts
            if len(calls) == 40:
                run_client(tmp_path, monkeypatch, path, "--block_chunks", "1", name="shared")
            return download(*da, **dk)

        vol.download = counted
        return vol

    monkeypatch.setattr(cloudvolume, "CloudVolume", counting)
    shared = run_client(tmp_path, monkeypatch, path, "--block_chunks", "1", name="shared")
    assert len(calls) > 40, "the second run never started"
    assert md5(shared) == md5(reference)


def test_block_chunks_with_position_raises(tmp_path, monkeypatch):
    """The --position path is not masked, so blocks do not apply - and its
    bare `except:` would turn any error raised inside it into a silent
    webknossos fallback, so this is refused before that try."""
    from emimesh.clients import download_data as client

    monkeypatch.setattr(
        sys,
        "argv",
        ["emi-download-data", "--position", "1-2-3", "--block_chunks", "1",
         "--output", str(tmp_path / "raw.vti")],
    )
    with pytest.raises(ValueError, match="block_chunks"):
        client.main()


############################################################################################
### exact skipping: each cell only in the blocks that meet its L2 chunks
############################################################################################

# The local volume's "graph": chunks of 4 x 4 x 2 mip-0 voxels starting at the
# volume's voxel_offset (chunks_start_at_voxel_offset True, as on minnie65).
# Its L2 chunks are computed from the volume's own labels, so the fixture gives
# the guarantee CAVE gives: every voxel of a cell lies in one of its chunks.
GRAPH_CHUNK = (4, 4, 2)


def l2_boxes_of(S, cell_id, chunk, offset, base_res):
    """The 'graph' of a test volume: nm boxes of the chunks holding a mip-0
    voxel of cell_id. S[i, j, k] is base voxel offset + (i, j, k), and the
    chunks start at offset, so a voxel's chunk is (i, j, k) // chunk."""
    positions = np.unique(np.argwhere(S == cell_id) // np.asarray(chunk), axis=0)
    return chunk_boxes_nm(positions, chunk, offset, base_res)


def keep_boxes(offset=(0, 0, 0)):
    return {c: l2_boxes_of(segmentation(), c, GRAPH_CHUNK, offset, MIP_RES) for c in PAIR}


def encode(layer, xyz, layer_bits=8, spatial_bits=10):
    """An L2-style node id (the inverse of download_blocks.decode_chunk_positions)."""
    s = 64 - layer_bits
    v = layer << s
    for i, c in enumerate(xyz):
        v |= c << (s - (i + 1) * spatial_bits)
    return np.uint64(v)


@pytest.mark.parametrize("offset", [(0, 0, 0), (3, 5, 2)])
def test_skip_download_equals_the_wholebox_download(tmp_path, monkeypatch, offset):
    path = local_volume(tmp_path, monkeypatch, offset)
    whole, _ = download(path)
    skipped, _ = download(path, block_chunks=1, keep_boxes_nm=keep_boxes(offset))
    np.testing.assert_array_equal(skipped, whole)


def add_mode_mip(path):
    """Give the local volume a mip 1, (32, 32, 40) nm: a 2x2x1 mode downsample
    of the stored array, ties to the largest id (always one of the children).
    CloudVolume floors the voxel_offset (3, 5, 2) to (1, 2, 2), so with an odd
    x offset the pyramid is shifted half a mip voxel - as its add_scale warns."""
    import cloudvolume

    S = segmentation()
    nx, ny, nz = S.shape[0] // 2, S.shape[1] // 2, S.shape[2]
    groups = S.reshape(nx, 2, ny, 2, nz).transpose(0, 2, 4, 1, 3).reshape(nx, ny, nz, 4)
    M = np.zeros((nx, ny, nz), S.dtype)
    best_n = np.full((nx, ny, nz), -1)
    for L in np.unique(S):  # ascending, so >= hands a tie to the larger id
        n = (groups == L).sum(-1)
        M[n >= best_n] = L
        best_n = np.maximum(best_n, n)
    vol = cloudvolume.CloudVolume(path, mip=0)
    vol.add_scale((2, 2, 1), chunk_size=(8, 8, 8))
    vol.commit_info()
    v1 = cloudvolume.CloudVolume(path, mip=1)
    v1[v1.bounds] = M


@pytest.mark.parametrize("block_chunks", [1, 2])
def test_skip_at_a_coarser_mip_equals_the_wholebox_download(
    tmp_path, monkeypatch, capsys, block_chunks
):
    """The download mip is not the graph's base: boxes from the mip-0 'graph'
    (odd offset), download at mip 1, blocks of 1 or 2 chunks. Passing the base
    resolution, or the chunk size for the block edge, into blocks_meeting_boxes
    drops voxels here."""
    offset = (3, 5, 2)
    path = local_volume(tmp_path, monkeypatch, offset)
    add_mode_mip(path)
    kwargs = dict(position_resolution=VIEWER_RES, cell_ids_bbox_surrounding=(PAIR, bbox(), False))
    whole, res = download_cloudvolume(path, 1, None, None, **kwargs)
    assert list(res) == [32, 32, 40]
    assert set(np.unique(whole).tolist()) == {0, 1, 2}
    capsys.readouterr()
    skipped, _ = download_cloudvolume(
        path, 1, None, None, block_chunks=block_chunks, keep_boxes_nm=keep_boxes(offset), **kwargs
    )
    np.testing.assert_array_equal(skipped, whole)
    kept = re.findall(r"cell (\d+): kept (\d+) of (\d+) blocks", capsys.readouterr().out)
    assert len(kept) == 2


def test_skip_equals_full_sweep(tmp_path, monkeypatch):
    """The offline analogue of the md5 gates: the client with
    --skip_empty_blocks True writes the same raw.vti as without it."""
    from emimesh.clients import download_data as client

    monkeypatch.setattr(client, "l2_chunk_boxes_nm", lambda cell_id: keep_boxes()[cell_id])
    path = local_volume(tmp_path, monkeypatch)
    whole = run_client(tmp_path, monkeypatch, path, name="whole")
    skipped = run_client(
        tmp_path, monkeypatch, path, "--block_chunks", "1", "--skip_empty_blocks", "True",
        name="skipped",
    )
    assert md5(skipped) == md5(whole)
    assert stray_files(skipped) == set()


def test_skip_fetches_fewer_blocks(tmp_path, monkeypatch, capsys):
    """The provenance line, and that it reports a saving: neither blob meets
    every one of the 4 x 4 x 2 blocks."""
    path = local_volume(tmp_path, monkeypatch)
    download(path, block_chunks=1, keep_boxes_nm=keep_boxes())
    kept = re.findall(r"cell (\d+): kept (\d+) of (\d+) blocks", capsys.readouterr().out)
    assert [int(c) for c, _, _ in kept] == PAIR
    assert all(0 < int(n) < int(m) for _, n, m in kept)


def test_skip_falls_back_to_every_block_when_cave_fails(tmp_path, monkeypatch, capsys):
    """Review Focus 1: CAVE down mid-run (materialize returned 503 on
    2026-12-09). The run goes on with every block, says so once, and writes the
    same file."""
    from emimesh.clients import download_data as client

    def down(cell_id):
        raise ConnectionError("503 Service Unavailable")

    monkeypatch.setattr(client, "l2_chunk_boxes_nm", down)
    path = local_volume(tmp_path, monkeypatch)
    whole = run_client(tmp_path, monkeypatch, path, name="whole")
    capsys.readouterr()
    skipped = run_client(
        tmp_path, monkeypatch, path, "--block_chunks", "1", "--skip_empty_blocks", "True",
        name="skipped",
    )
    out = capsys.readouterr().out
    warnings = [line for line in out.splitlines() if line.startswith("WARNING")]
    assert warnings == [
        "WARNING: chunkedgraph unavailable (503 Service Unavailable); "
        "fetching every block (same output, slower)"
    ]
    assert "kept" not in out  # the full sweep: no per-cell skip line
    assert md5(skipped) == md5(whole)


def fake_cave_client(ids, calls):
    """Stands in for CAVEclient: a graph with chunks of (4, 4, 2) base voxels
    of (8, 8, 40) nm starting at voxel_offset (3, 5, 1), whose get_leaves
    answers ids once and raises if asked again."""

    class _ChunkedGraph:
        segmentation_info = {
            "graph": {
                "chunk_size": [4, 4, 2],
                "n_bits_for_layer_id": 8,
                "spatial_bit_masks": {"1": 10, "2": 10, "3": 9},
                "cv_mip": 0,
            },
            "chunks_start_at_voxel_offset": True,
            "scales": [{"resolution": [8, 8, 40], "voxel_offset": [3, 5, 1]}],
        }

        def get_leaves(self, root_id, stop_layer=None):
            assert stop_layer == 2
            calls.append(root_id)
            if len(calls) > 1:
                raise AssertionError("get_leaves called twice: the L2 cache was not read")
            return ids

    class _Client:
        def __init__(self, *a, **k):
            self.chunkedgraph = _ChunkedGraph()

    return _Client


def test_l2_chunk_boxes_reads_layout_from_segmentation_info(tmp_path, monkeypatch):
    """Nothing about the graph is hard-coded: bits, chunk size, offset and
    whether chunks start at it all come from segmentation_info. The L2 ids are
    cached; the second call must not ask get_leaves again."""
    from emimesh import cave_query
    from emimesh.download_blocks import decode_chunk_positions

    ids = np.array([encode(2, (0, 0, 0)) | np.uint64(7), encode(2, (2, 1, 0)) | np.uint64(8),
                    encode(2, (2, 1, 0)) | np.uint64(9)])
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cave_query, "CAVEclient", fake_cave_client(ids, calls))
    expected = chunk_boxes_nm(
        np.unique(decode_chunk_positions(ids, 8, 10), axis=0), (4, 4, 2), (3, 5, 1), (8, 8, 40)
    )
    first = cave_query.l2_chunk_boxes_nm(PAIR[0])
    second = cave_query.l2_chunk_boxes_nm(PAIR[0])
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)
    assert len(first) == 2  # two L2 nodes in one chunk give one box
    assert calls == [PAIR[0]]


def test_l2_chunk_boxes_refuses_an_empty_answer(tmp_path, monkeypatch):
    """No L2 node means CAVE does not know the root, not that the cell is
    empty: raise, so the client falls back to every block - and cache nothing,
    so the next run asks again."""
    from emimesh import cave_query

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cave_query, "CAVEclient", fake_cave_client(np.array([], np.uint64), []))
    with pytest.raises(ValueError, match="no L2 node"):
        cave_query.l2_chunk_boxes_nm(PAIR[0])
    assert not (tmp_path / cave_query.L2_CACHE).exists()


def test_keep_boxes_need_block_chunks(tmp_path, monkeypatch):
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="block_chunks"):
        download(path, keep_boxes_nm=keep_boxes())


def test_skip_empty_blocks_help_says_exact():
    from emimesh.clients import download_data as client

    help_text = " ".join(client.build_parser().format_help().split())
    assert "Exact. With --block_chunks" in help_text
    assert "approximate" not in help_text.lower()


def test_skip_empty_blocks_without_block_chunks_raises(tmp_path, monkeypatch):
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="block_chunks"):
        run_client(tmp_path, monkeypatch, path, "--skip_empty_blocks", "True")


def test_skip_empty_blocks_must_be_true_or_false(tmp_path, monkeypatch):
    """A typo must not silently mean off."""
    path = local_volume(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="skip_empty_blocks"):
        run_client(
            tmp_path, monkeypatch, path, "--block_chunks", "1", "--skip_empty_blocks", "ture"
        )


############################################################################################
### the raw cache
############################################################################################


def test_skip_and_block_size_do_not_change_the_key():
    """Skipping is exact now, so neither key changes the image: one cache entry
    for all of them. Review Focus 4: entries written by the approximate version
    hashed both keys, so they are orphaned under the new key, never served."""
    base = {
        "cloudpath": "precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300",
        "position": "0-0-0",
        "mip": 4,
        "size": 300_000,
        "cell_ids": PAIR,
        "cell_padding": 20,
        "cell_table_name": "aibs_metamodel_celltypes_v661",
        "cell_keep_surrounding": False,
        "cell_point_type": "soma",
    }
    k = raw_cache_key(base)
    assert raw_cache_key({**base, "skip_empty_blocks": True, "block_chunks": 4}) == k
    assert raw_cache_key({**base, "skip_empty_blocks": "False", "block_chunks": 2}) == k


def test_block_chunks_does_not_change_the_raw_cache_key():
    """A pure performance knob: the image is byte-identical with or without
    it (test_client_block_download_writes_the_same_raw_vti; the plan's Step 10
    gate on real data), so it must not split the cache."""
    raw = {"cell_ids": PAIR, "mip": "auto", "size": 300_000}
    assert raw_cache_key({**raw, "block_chunks": 4}, dx=200) == raw_cache_key(raw, dx=200)
