"""
Configs and a staged run script for the ex3 timing sweep: wall time and peak
memory of every pipeline rule over a size x dx grid, on genoaxq, plus one point
on milanq to compare node types.

usage (from the emimesh root, on ex3):
    python benchmarks/ex3_sweep/make_configs.py
    nohup config_files/bench/run_sweep.sh 1 > logs/bench_stage1.log 2>&1 &

Design: docs/plans/2026-12-14-ex3-timing-benchmark-design.md (outer repo).
"""

import argparse
import copy
import os
from pathlib import Path

import yaml

SIZES_UM = [150, 300, 600, 1150]
DXS = [800, 400, 200]
PRIMARY = "genoaxq"
# the one point repeated on the other partitions: n = 750, cheap but past the
# sizes where start-up costs dominate
PARTITION_POINT = (300, 400)
# defq dropped on 2026-12-14: busy
EXTRA_PARTITIONS = ["milanq"]

# The neuron pair of config_files/neuron_pair.yml. Embedded instead of read from
# disk: config_files/** is gitignored, so this committed copy is the record of
# what was benchmarked.
TEMPLATE = {
    "raw": {
        "cloudpath": "precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300",
        "position": "0-0-0",
        "mip": "auto",
        "cell_ids": [864691135725475243, 864691135976964931],
        "cell_padding": 20,
        "cell_table_name": "aibs_metamodel_celltypes_v661",
        "cell_keep_surrounding": False,
        "cell_point_type": "soma",
    },
    "processing": {
        "slab_size": 128,  # slab mode everywhere: bounded memory, identical output
        "operation": [
            "removeislands minsize={minsize}",
            "dilate radius=2",
            "smooth iterations=1 radius=2",
            "erode radius=2",
        ],
    },
    "meshing": {},
}

# sbatch --time (minutes) per stage, overriding the Snakefile's time=30 /
# size_to_minutes. Starting guesses: check them against `sinfo -o "%P %l"` before
# stages 2 and 3 and lower any value above the partition limit. Every rule that
# can run long is listed: one left out gets the default time=60 at every stage,
# and a download killed at 60 min ends the point before anything is measured.
# labelMesh and generateAnalysisPlot only read a small yml and stay at 60.
STAGE_MINUTES = {
    1: {
        "downloadImageData": 120,
        "processImageData": 120,
        "extractSurfaces": 120,
        "generateMesh": 720,
        "evaluateMesh": 60,
        "takeScreenshot": 60,
    },
    2: {
        "downloadImageData": 480,
        "processImageData": 480,
        "extractSurfaces": 480,
        "generateMesh": 2880,
        "evaluateMesh": 240,
        "takeScreenshot": 240,
    },
    3: {
        "downloadImageData": 1440,
        "processImageData": 1440,
        "extractSurfaces": 1440,
        "generateMesh": 4320,
        "evaluateMesh": 720,
        "takeScreenshot": 720,
    },
}


def stage_of(n):
    """Stage of a point with n voxels per side: the small points run first, and
    their scaling fit decides whether the larger stages are submitted."""
    if n <= 750:
        return 1
    if n <= 1500:
        return 2
    return 3


def _point(size_um, dx, partition):
    n = size_um * 1000 / dx
    return {
        "size_um": size_um,
        "dx": dx,
        "partition": partition,
        "n": n,
        "stage": stage_of(n),
        "name": f"bench/s{size_um}_dx{dx}_{partition}",
    }


def grid_points():
    """Every point of the sweep, in run order: by stage, then n, PRIMARY first, so
    the genoaxq run of the partition point downloads the raw volume that the
    milanq run then takes from the cache."""
    pts = [_point(s, dx, PRIMARY) for s in SIZES_UM for dx in DXS]
    pts += [_point(*PARTITION_POINT, p) for p in EXTRA_PARTITIONS]
    return sorted(pts, key=lambda p: (p["stage"], p["n"], p["partition"] != PRIMARY))


def point_config(point):
    """The config dict for `snakemake --configfile` of one point."""
    dx = point["dx"]
    c = copy.deepcopy(TEMPLATE)
    c = {"name": point["name"], **c}
    c["raw"]["size"] = point["size_um"] * 1000
    c["processing"] = {"dx": dx, **c["processing"]}
    # the pieces removed keep the same physical volume: 10000 voxels at dx 200,
    # as in neuron_pair.yml (1250 at dx 400, 156 at dx 800 in the other configs)
    minsize = round(10000 * (200 / dx) ** 3)
    c["processing"]["operation"] = [
        op.format(minsize=minsize) for op in c["processing"]["operation"]
    ]
    c["meshing"]["envelopsize"] = dx // 2  # 50% of dx, as in the template
    return c


def snakemake_command(point, configfile):
    """One Snakemake run of a point. The partition goes in --default-resources,
    with the profile's other defaults repeated (a command-line value replaces the
    profile's list), so the ex3 profile, which has local edits on ex3, is left as
    it is."""
    times = " ".join(f"{rule}:time={t}" for rule, t in STAGE_MINUTES[point["stage"]].items())
    return (
        f"snakemake --profile ex3 --configfile {configfile} "
        f"--default-resources partition={point['partition']} "
        "mem_mb=0 time=60 ntasks=1 nodes=1 gpus=0 "
        f"--set-resources {times}"
    )


def run_script(points, configfiles):
    """bash script running one stage (argument 1, 2 or 3), one point after the
    other: two Snakemake runs in one checkout block each other's lock. A failed
    point is reported and the next one starts."""
    lines = [
        "#!/bin/bash",
        "# generated by benchmarks/ex3_sweep/make_configs.py",
        "set -u",
        "# the emimesh root: configfile paths and --profile are relative to it",
        'cd "$(dirname "$0")/../.."',
        'case "$1" in',
    ]
    for stage in sorted({p["stage"] for p in points}):
        lines.append(f"{stage})")
        for p, f in zip(points, configfiles):
            if p["stage"] == stage:
                lines.append(f'  {snakemake_command(p, f)} || echo "FAILED {p["name"]}"')
        lines.append("  ;;")
    lines += ['*) echo "usage: run_sweep.sh 1|2|3"; exit 1 ;;', "esac", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--outdir", default="config_files/bench")
    parser.add_argument("--script", default="config_files/bench/run_sweep.sh")
    args = parser.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    points = grid_points()
    configfiles = []
    for p in points:
        # the name's "bench/" is a results subfolder, not part of the file name
        f = outdir / (p["name"].split("/", 1)[1] + ".yml")
        with open(f, "w") as fh:
            yaml.safe_dump(point_config(p), fh, sort_keys=False)
        configfiles.append(str(f))
        print(f"wrote {f} (n = {p['n']:g}, stage {p['stage']})")

    script = Path(args.script)
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(run_script(points, configfiles))
    os.chmod(script, 0o755)
    for stage in sorted({p["stage"] for p in points}):
        print(f"stage {stage}: {sum(p['stage'] == stage for p in points)} points")
    print(f"wrote {script}")


if __name__ == "__main__":
    main()
