"""The ex3 timing sweep's config generator (benchmarks/ex3_sweep/make_configs.py).

The configs it writes are gitignored (config_files/**), so the generator is the
record of what was benchmarked: these tests pin the grid and every value that
differs between its points.
"""

import importlib.util
from pathlib import Path

import yaml

_path = Path(__file__).parents[1] / "benchmarks" / "ex3_sweep" / "make_configs.py"
_spec = importlib.util.spec_from_file_location("make_configs", _path)
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def test_grid_has_13_points():
    """defq dropped on 2026-12-14 (busy): genoaxq grid + one milanq point."""
    pts = mc.grid_points()
    assert len(pts) == 13
    assert sum(p["partition"] == "genoaxq" for p in pts) == 12
    assert {p["name"] for p in pts if p["partition"] != "genoaxq"} == {"bench/s300_dx400_milanq"}


def test_stage_of():
    assert [mc.stage_of(n) for n in (187.5, 750, 1437.5, 1500, 2875, 5750)] == [1, 1, 2, 2, 3, 3]


def test_grid_order_primary_first_within_stage():
    """genoaxq first, so it downloads the raw that milanq then reuses."""
    pts = mc.grid_points()
    assert [p["stage"] for p in pts] == sorted(p["stage"] for p in pts)
    names = [p["name"] for p in pts]
    assert names.index("bench/s300_dx400_genoaxq") < names.index("bench/s300_dx400_milanq")


def test_point_config_fields():
    p = next(p for p in mc.grid_points() if p["name"] == "bench/s300_dx400_genoaxq")
    c = mc.point_config(p)
    assert c["name"] == "bench/s300_dx400_genoaxq"
    assert c["raw"]["size"] == 300000 and c["raw"]["mip"] == "auto"
    assert c["raw"]["cell_ids"] == [864691135725475243, 864691135976964931]
    assert c["processing"]["dx"] == 400 and c["processing"]["slab_size"] == 128
    assert c["meshing"]["envelopsize"] == 200


def test_minsize_scales_with_dx_cubed():
    ops = {
        p["dx"]: mc.point_config(p)["processing"]["operation"][0]
        for p in mc.grid_points()
        if p["size_um"] == 300 and p["partition"] == "genoaxq"
    }
    assert ops == {
        800: "removeislands minsize=156",
        400: "removeislands minsize=1250",
        200: "removeislands minsize=10000",
    }


def test_command_has_partition_and_times():
    p = next(p for p in mc.grid_points() if p["partition"] == "milanq")
    cmd = mc.snakemake_command(p, "config_files/bench/s300_dx400_milanq.yml")
    assert "--profile ex3" in cmd
    assert "--configfile config_files/bench/s300_dx400_milanq.yml" in cmd
    assert "--default-resources partition=milanq mem_mb=0 time=60 ntasks=1 nodes=1 gpus=0" in cmd
    assert "processImageData:time=120" in cmd and "generateMesh:time=720" in cmd


def test_main_writes_configs_and_script(tmp_path):
    mc.main(["--outdir", str(tmp_path / "bench"), "--script", str(tmp_path / "run_sweep.sh")])
    files = sorted((tmp_path / "bench").glob("*.yml"))
    assert len(files) == 13 and all("/" not in f.stem for f in files)
    c = yaml.safe_load((tmp_path / "bench" / "s300_dx400_genoaxq.yml").read_text())
    assert c["raw"]["size"] == 300000
    script = (tmp_path / "run_sweep.sh").read_text()
    assert script.startswith("#!/bin/bash") and 'case "$1" in' in script
    assert 'cd "$(dirname "$0")/../.."' in script
    assert script.count("snakemake ") == 13


def test_every_long_rule_gets_a_stage_time():
    """A rule left out of STAGE_MINUTES runs at the default time=60 at every stage:
    a stage-3 download or screenshot would be killed before anything is measured."""
    p = next(p for p in mc.grid_points() if p["name"] == "bench/s1150_dx200_genoaxq")
    cmd = mc.snakemake_command(p, "x.yml")
    for rule in ("downloadImageData", "processImageData", "extractSurfaces", "generateMesh",
                 "evaluateMesh", "takeScreenshot"):  # fmt: skip
        assert f"{rule}:time=" in cmd
