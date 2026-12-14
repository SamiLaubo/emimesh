import argparse
import time
import pyvista as pv
from pathlib import Path
import numba
import numpy as np
import fastremap
import yaml
from emimesh.process_image_data import process_image
from emimesh.process_slabs import process_image_slabs
from emimesh.label_map import compose_label_map, load_label_map, translate_operation_labels
from emimesh.timing import report, timed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", help="input data", type=str)
    parser.add_argument(
        "--output", help="output filename", type=str, default="processeddata.vti"
    )
    parser.add_argument("--nworkers", help="number of workers", type=int, default=1)
    parser.add_argument("--dx", help="target resolution", type=int, default=None)
    parser.add_argument("--ncells", help="number of cells", type=int, default=None)
    parser.add_argument("--label_map", help="sidecar mapping the raw image's labels back to MICrONS root ids", type=str, default=None)
    parser.add_argument('-o','--operation', nargs='+', action='append', help="operations to be performed on the segmented image")
    parser.add_argument(
        "--slab_size",
        help="process in z-slabs of this many output voxels (bounded memory, identical "
        "output); scratch memmaps go beside --output, which must not be on tmpfs",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--slab_workers",
        help="with --slab_size: slabs processed at once, in worker processes that share "
        "--nworkers numba threads (memory grows with it; see --slab_mem_gb)",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--slab_mem_gb",
        help="with --slab_size: memory budget in GiB that lowers --slab_workers to fit "
        "(estimated, printed at the start); nothing else bounds memory on ex3's Slurm",
        type=float,
        default=None,
    )

    args = parser.parse_args()
    if args.slab_size is None and (args.slab_workers != 1 or args.slab_mem_gb is not None):
        raise ValueError("--slab_workers and --slab_mem_gb need --slab_size")
    n_parallel = args.nworkers
    print(f"Using {n_parallel} workers...")
    start = time.time()

    if args.slab_size is not None:
        if args.ncells is not None:
            raise NotImplementedError("--ncells is not supported with --slab_size; run without --slab_size")
        label_map = load_label_map(args.infile, args.label_map)
        # the memmaps live beside the output, on its disk (see --slab_size)
        scratch_dir = Path(args.output).parent
        scratch_dir.mkdir(parents=True, exist_ok=True)
        imggrid, combinedmap, cell_labels, cell_counts = process_image_slabs(
            args.infile,
            args.dx,
            translate_operation_labels(args.operation, label_map),
            args.slab_size,
            num_threads=args.nworkers,
            scratch_dir=scratch_dir,
            workers=args.slab_workers,
            mem_gb=args.slab_mem_gb,
        )
    else:
        # read image file
        with timed("read"):
            imggrid = pv.read(args.infile)

        label_map = load_label_map(args.infile, args.label_map)

        imggrid, combinedmap, cell_labels, cell_counts = process_image(imggrid,
                                                                       dx=args.dx,
                                               operations=translate_operation_labels(args.operation, label_map),
                                               ncells=args.ncells,
                                               num_threads=args.nworkers)

    mesh_statistics = dict()
    mesh_statistics["cell_labels"] = cell_labels
    mesh_statistics["cell_counts"] = cell_counts
    mesh_statistics["mapping"] = compose_label_map(label_map, combinedmap)

    for k, v in mesh_statistics.items():
        mesh_statistics[k] = np.array(v).tolist()

    resdir = Path(args.output).parent
    resdir.mkdir(parents=True, exist_ok=True)

    with open(resdir / "imagestatistic.yml", "w") as mesh_stat_file:
        yaml.dump(mesh_statistics, mesh_stat_file)

    with timed("write"):
        imggrid.save(args.output)
    report("total", time.time() - start)

if __name__ == "__main__":
    main()