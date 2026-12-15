import argparse
import os
import time

import numba
import pyvista as pv
from imagemesh.curved import (
    adaptive_snap_boundaries,
    convert_to_quadratic,
    print_quality_stats,
    straighten_inverted_cells,
)

from emimesh.evaluate_mesh import lstr
from emimesh.tetwild_watch import mesh_surface_watched


def main():
    parser = argparse.ArgumentParser(
        description="Simplify a multi-label surface and tetrahedralize it with fTetWild."
    )
    parser.add_argument("--infile", help="multi-label surface with 'boundary_labels'", type=str)
    parser.add_argument(
        "--envelopsize",
        help="absolute size of the fTetWild surface envelope (in nm)",
        type=float,
    )
    parser.add_argument("--stopquality", help="fTetWild mesh quality score", type=float, default=10)
    parser.add_argument(
        "--simplify_eps",
        help="absolute distance tolerance of the surface simplification (in nm), 0 to skip, "
        "default 0.5 voxels",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--edge_length_fac",
        help="fTetWild target edge length relative to the bounding box diagonal",
        type=float,
        default=0.05,
    )
    parser.add_argument("--output", help="output filename", type=str)
    parser.add_argument(
        "--surface_output", help="optional output of the simplified surface", type=str
    )
    parser.add_argument(
        "--max_threads",
        help="threads of the simplification (numba) and of fTetWild; 0 for all CPUs this "
        "process may run on (the whole node, or the Slurm allocation if Slurm pins CPUs)",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--stall_passes",
        help="stop fTetWild when its worst element has not improved (see --stall_improvement) "
        "for this many optimisation passes, and rerun it with the passes up to the best one; "
        "0 to let it run to stopquality or --max_opt_passes",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--stall_improvement",
        help="relative decrease of the worst energy that counts as an improvement",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--max_opt_passes",
        help="hard limit of fTetWild's optimisation passes (its num_opt_iter)",
        type=int,
        default=80,
    )
    parser.add_argument(
        "--curved",
        help="curved (10-node) tets, with their boundary and interface nodes snapped onto "
        "the unsimplified surface (True or False)",
        type=str_to_bool,
        default=False,
    )

    args = parser.parse_args()
    args.max_threads = set_num_threads(args.max_threads)
    surf = pv.read(args.infile)
    if args.simplify_eps is None:
        args.simplify_eps = 0.5 * float(surf.field_data["dx"][0])
    volmesh, dec = mesh_surface_watched(
        surf,
        envelopsize=args.envelopsize,
        simplify_eps=args.simplify_eps,
        stall_passes=args.stall_passes,
        stall_improvement=args.stall_improvement,
        stop_energy=args.stopquality,
        num_opt_iter=args.max_opt_passes,
        edge_length_fac=args.edge_length_fac,
        num_threads=args.max_threads,
    )
    if args.curved:
        volmesh = curve_mesh(volmesh, surf)
    if args.surface_output:
        dec.save(args.surface_output)
    pv.save_meshio(args.output, volmesh)
    print(volmesh.array_names)


def set_num_threads(max_threads):
    """Thread count for numba and fTetWild: max_threads, or with 0 all CPUs the
    process may run on. Returns the count used.

    Without this the simplification used numba's default, every CPU of the node,
    whatever --max_threads said (~100 busy cores on genoaxq for 24 requested)."""
    n = max_threads if max_threads > 0 else len(os.sched_getaffinity(0))
    # numba cannot exceed the pool size it started with (NUMBA_NUM_THREADS)
    numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
    print(f"threads: {n} (numba {numba.get_num_threads()})")
    return n


def str_to_bool(value):
    """Parse True/False as written by the Snakefile from a config value."""
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected True or False, got {value!r}")


def curve_mesh(mesh, surf):
    """
    Quadratic version of the labelled tet mesh, with the nodes of its boundary
    and interface facets snapped onto the sheets of surf ('boundary_labels')
    with the same label pair, without inverting any cell.
    """
    start = time.time()
    quad = convert_to_quadratic(mesh)
    for name in mesh.field_data.keys():
        quad.field_data[name] = mesh.field_data[name]
    adaptive_snap_boundaries(quad, surf, label_array=lstr)
    n_bad = straighten_inverted_cells(quad)
    if n_bad:
        print(f"warning: {n_bad} cells are still inverted")
    print_quality_stats(quad, "curved mesh")
    quad.field_data["runtime"] = mesh.field_data["runtime"] + time.time() - start
    return quad


if __name__ == "__main__":
    main()
