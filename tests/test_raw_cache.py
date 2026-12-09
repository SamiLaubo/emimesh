"""Keying the raw volume on what determines it, not on the config's name.

Measured: of the 14 configs in results/single_neuron_processing/results/, 12
share a byte-identical raw.vti. Every dx or operation sweep redownloads the
same volume because the path is keyed on `name`. Keying it on the download's
own inputs makes a sweep download once.
"""

import pytest

from emimesh import raw_cache
from emimesh.raw_cache import raw_cache_key

RAW = {
    "cloudpath": "precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300",
    "mip": 4,
    "size": 300_000,
    "cell_ids": [864691135725475243, 864691135976964931],
    "cell_padding": 20,
    "cell_table_name": "aibs_metamodel_celltypes_v661",
    "cell_keep_surrounding": False,
    "cell_point_type": "soma",
}


def test_same_download_inputs_give_the_same_key():
    assert raw_cache_key(RAW) == raw_cache_key(dict(RAW))


@pytest.mark.parametrize("key,value", [
    ("cell_padding", 40),
    ("size", 400_000),
    ("cell_point_type", "branch"),
    ("cell_table_name", "other_table"),
    ("cell_keep_surrounding", True),
    ("mip", 5),
    ("cloudpath", "precomputed://gs://elsewhere"),
])
def test_bbox_determining_keys_change_the_key(key, value):
    """Each of these moves the bounding box or the voxels in it, so sharing a
    cache entry across them would silently reuse the wrong volume."""
    assert raw_cache_key({**RAW, key: value}) != raw_cache_key(RAW)


def test_cell_id_order_is_significant():
    """Label 1 vs 2 swaps between the two cells, so the images differ."""
    assert raw_cache_key({**RAW, "cell_ids": RAW["cell_ids"][::-1]}) != raw_cache_key(RAW)


def test_root_ids_hash_as_exact_integers():
    """8.6e17 ids one apart must not collide through a float."""
    assert raw_cache_key({**RAW, "cell_ids": [864691135725475243, 1]}) != \
           raw_cache_key({**RAW, "cell_ids": [864691135725475244, 1]})


def test_an_unrecognised_raw_key_still_changes_the_key():
    """Everything under raw: is passed verbatim to emi-download-data by
    dict_to_optionsstring, so "unrelated key" and "download-determining key"
    are the same set in practice. An allow-list would make a key nobody
    remembered to add silently share the wrong volume - and the volume is the
    expensive, hard-to-notice artefact. Fail toward a redundant download.

    Not hypothetical: 60 configs under config_files/sscp_configs/ carry
    `cell_max_size`, which no allow-list here would have known about.
    """
    assert raw_cache_key({**RAW, "cell_max_size": 1000}) != raw_cache_key(RAW)


def test_keys_that_cannot_affect_the_download_are_excluded():
    """Only an explicit, short deny-list is ignored."""
    assert raw_cache_key({**RAW, "output": "somewhere/else.vti"}) == raw_cache_key(RAW)


def test_every_shipped_config_still_hashes_distinctly():
    """A collision here means two configs silently share one volume."""
    import glob

    import yaml as _yaml

    keys = {}
    for f in glob.glob("config_files/**/*.yml", recursive=True):
        cfg = _yaml.safe_load(open(f)) or {}
        if "raw" not in cfg:
            continue
        k = raw_cache_key(cfg["raw"], dx=cfg.get("processing", {}).get("dx"))
        assert k not in keys, f"{f} collides with {keys[k]}"
        keys[k] = f
    assert len(keys) > 600  # 680 at the time of writing


def test_dx_is_ignored_for_an_integer_mip():
    """The 12-of-14 case: sharing across a dx sweep is the point."""
    assert raw_cache_key(RAW, dx=200) == raw_cache_key(RAW, dx=400)


def test_dx_is_part_of_the_key_when_mip_is_auto():
    """dx 200 -> mip 4, dx 400 -> mip 5: different volumes under one config
    value, and the Snakefile cannot resolve which until CloudVolume is open."""
    auto = {**RAW, "mip": "auto"}
    assert raw_cache_key(auto, dx=200) != raw_cache_key(auto, dx=400)


def test_format_version_is_in_the_key(monkeypatch):
    """A raw.vti written before the uint8 + sidecar change must not be reused
    under the new format. results/ is 103 GB and shared across worktrees, so
    stale entries are real."""
    before = raw_cache_key(RAW)
    monkeypatch.setattr(raw_cache, "RAW_FORMAT_VERSION", 99)
    assert raw_cache_key(RAW) != before


def test_key_is_a_short_hex_digest():
    """It becomes a directory name."""
    key = raw_cache_key(RAW)
    assert len(key) == 16
    assert all(c in "0123456789abcdef" for c in key)
