"""Addressing the raw volume by what produced it.

results/{name}/raw/raw.vti keys the download on the config's name, so every
config downloads its own copy. Measured on this repo: of the 14 configs under
results/single_neuron_processing/results/, 12 hold a byte-identical raw.vti -
they differ only in dx and the morphology operations, neither of which touches
the download. A dx or sigma_e sweep over one pair therefore pays the download
once per point instead of once.

Keying the path on the download's own inputs makes those 12 one entry.
"""

import hashlib
import json

__all__ = ["raw_cache_key", "RAW_FORMAT_VERSION", "RAW_DENY"]

# Bumped whenever the bytes in raw.vti change meaning. Version 2 is the uint8
# label image plus the root-id sidecar; version 1 was the uint64 root-id image
# and no longer exists. Without this in the key, a raw.vti written before that
# change hashes the same as one written after and is silently reused in the
# new format's place - and emimesh/results is 103 GB shared across every
# worktree, so pre-change entries are a live risk, not a hypothetical one.
RAW_FORMAT_VERSION = 2

# A DENY-list, not an allow-list, and the direction matters. The Snakefile
# hands every key under raw: to emi-download-data verbatim via
# dict_to_optionsstring, so in practice every one of them can move the
# bounding box or the voxels in it. An allow-list would silently share the
# wrong volume the first time someone adds a setting and forgets to list it
# here - and the volume is the expensive artefact nobody re-checks. Hashing
# everything means a forgotten key costs a redundant download instead.
# (config_files/sscp_configs/*.yml already carry a `cell_max_size` that no
# allow-list written here would have known about.)
#
# block_chunks and skip_empty_blocks are the other entries: how the masked
# download is cut into requests and which of them are sent, not what it
# downloads. Skipping is exact (blocks meeting the cells' chunkedgraph L2
# chunks), so the raw.vti is byte-identical with either or both
# (tests/test_blockwise_download.py, and md5 checks on the real pair), and
# hashing them would only split one volume in two. Entries written by the
# earlier, approximate skipping hashed both keys, so they are never served
# under the keys made here.
RAW_DENY = frozenset({"output", "block_chunks", "skip_empty_blocks"})


def _plain(value):
    """ints as ints, lists elementwise: json keeps 8.6e17 exact, and a numpy
    scalar's repr would not round-trip."""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, bool):  # before int: bool is an int subclass
        return value
    if isinstance(value, int):
        return int(value)
    return value


def raw_cache_key(raw_config, dx=None):
    """A short digest of everything that determines the downloaded volume.

    raw_config: the config's `raw:` section.
    dx: the processing voxel size. Part of the key ONLY when mip is "auto",
        because then the mip is not resolved until CloudVolume is open, long
        after the Snakefile has computed this path - two configs differing
        only in dx would otherwise collide on one entry while resolving to
        different mips. When mip is a number, dx is deliberately NOT in the
        key: sharing one download across a dx sweep is the whole point.
    """
    material = {k: _plain(v) for k, v in raw_config.items() if k not in RAW_DENY}
    material["__format__"] = RAW_FORMAT_VERSION
    if str(raw_config.get("mip", "")).strip().lower() == "auto":
        material["__dx__"] = dx

    blob = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
