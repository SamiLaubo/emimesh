import argparse
from pathlib import Path
import yaml
from imagemesh.image import np2pv
from emimesh.download_data import download_webknossos, download_cloudvolume, label_map_for
from emimesh.cave_query import get_cell_info, get_cell_pair_info, l2_chunk_boxes_nm
from emimesh.label_map import label_map_path


def parse_cell_selection(cell_idx, cell_idxs, cell_ids):
    """Which cells the config asks for.

    ("single", idx)          -> cell_idx, one cell of cell_type (the default)
    ("pair_idxs", [a, b])    -> two indices into the same type-filtered table
    ("pair_ids", [id1, id2]) -> two explicit MICrONS root ids, the reproducible
                                form that find_neuron_pairs.py emits

    A pair key replaces the single-cell selection rather than adding to it, so
    cell_idx alongside one is a config that does not say what it wants: that
    raises. cell_idx None (omitted) means index 0, the old default.
    """
    if cell_idxs is not None and cell_ids is not None:
        raise ValueError("give either cell_idxs or cell_ids, not both")
    if cell_idx is not None and (cell_idxs is not None or cell_ids is not None):
        raise ValueError(
            f"cell_idx ({cell_idx}) selects one cell and cannot be combined with "
            f"{'cell_idxs' if cell_idxs is not None else 'cell_ids'}, which selects a pair. "
            f"Drop cell_idx from the config."
        )

    for name, pair in (("cell_idxs", cell_idxs), ("cell_ids", cell_ids)):
        if pair is None:
            continue
        if len(pair) != 2:
            raise ValueError(f"{name} must name two cells, got {len(pair)}: {pair}")
        if pair[0] == pair[1]:
            raise ValueError(f"{name} names the same cell twice: {pair[0]}. A cell cannot be its own partner.")

    if cell_ids is not None:
        return ("pair_ids", cell_ids)
    if cell_idxs is not None:
        return ("pair_idxs", cell_idxs)
    return ("single", 0 if cell_idx is None else cell_idx)


def build_parser():
    """The CLI, split out of main() so the argument wiring is testable without
    reaching CAVE or CloudVolume."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cloudpath",
        help="path to cloud data",
        type=str,
        default="precomputed://gs://iarpa_microns/minnie/minnie65/seg",
    )
    parser.add_argument("--mip", help="resolution (0 is highest), or 'auto' to take the "
                                      "coarsest mip that still resolves --dx",
                        type=str, default="0")
    parser.add_argument("--dx", help="the isotropic voxel size (nm) the processing step "
                                     "will resample to. Only used to choose the mip when "
                                     "--mip auto; this is NOT emi-process-image-data's "
                                     "--dx, which does the resampling. The Snakefile "
                                     "passes both from processing.dx so they agree.",
                        type=float, default=None)
    parser.add_argument(
        "--position",
        help="point position in x-y-z integer pixel position \
              (can be copied from neuroglancer)",
        type=str,
    )
    parser.add_argument(
        "--position_resolution",
        help="voxel size (nm) of --position as x-y-z, i.e. neuroglancer's dimensions \
              (default: MICrONS explorer, 4-4-40; FlyEM male CNS: 8-8-8)",
        type=str,
        default="4-4-40",
    )
    parser.add_argument(
        "--size",
        help="cube side length of the volume to be downloaded (in nm)",
        type=str,
        default=1000,
    )
    parser.add_argument(
        "--output", help="output filename", type=str, default="data.xdmf"
    )
    parser.add_argument(
        "--cell_table_name",
        help="name of the table to query for cell types",
        type=str,
        default="aibs_metamodel_celltypes_v661",
    )
    parser.add_argument(
        "--cell_type",
        help="cell type to download (optional, will download a single cell of this type)\nAvailable types: neuron, astrocyte, microglia, oligo, pericyte, OPC",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--cell_neuron_type",
        help="specific neuron type to download (optional)",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--cell_idx",
        help="index of the cell type from table to download (optional, default 0). "
             "None rather than 0 by default so that giving it alongside a pair key "
             "can be told apart from leaving it out.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--cell_idxs",
        help="two indices into the cell type table, to download a pair of whole cells "
             "instead of one (optional). The Snakefile turns a YAML list into repeated flags.",
        type=int,
        action="append",
        default=None,
    )
    parser.add_argument(
        "--cell_ids",
        help="two MICrONS root ids, to download that specific pair of whole cells "
             "(optional). The reproducible form - see scripts/find_neuron_pairs.py. "
             "int, never float: a root id is ~8.6e17 and does not survive a double.",
        type=int,
        action="append",
        default=None,
    )
    parser.add_argument(
        "--cell_padding",
        help="padding around the cell skeleton bounding box in voxels (optional, default=100)",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--cell_keep_surrounding",
        help="keep surrounding cells in the bounding box (optional, default=False)",
        type=str,
        default="False",
    )
    parser.add_argument(
        "--cell_point_type",
        help="type of point to use for cell positioning (optional, default=soma)",
        type=str,
        default="soma",
    )
    parser.add_argument(
        "--block_chunks",
        help="masked download only: fetch each cell in blocks of this many storage chunks "
             "per axis (4 -> 256^3 on minnie65) into a file-backed image (an unnamed "
             "temporary file beside --output), instead of one whole-box mask per cell. The "
             "same raw.vti; peak RAM image + one block instead of image + one box "
             "(optional, default off)",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--skip_empty_blocks",
        help="Exact. With --block_chunks: fetch each cell only in the blocks that meet one "
             "of its chunkedgraph L2 chunks. Needs CAVE; without it every block is fetched, "
             "with a WARNING. True or False (optional, default False)",
        type=str,
        default="False",
    )

    return parser


def parse_true_false(name, value):
    """'True'/'False' as the Snakefile passes a YAML bool, any case. Anything
    else raises: a typo must not silently mean off."""
    v = str(value).strip().lower()
    if v == "true":
        return True
    if v == "false":
        return False
    raise ValueError(f"{name} must be True or False, got {value!r}")


def main():
    args = build_parser().parse_args()

    skip_empty_blocks = parse_true_false("skip_empty_blocks", args.skip_empty_blocks)
    if skip_empty_blocks and args.block_chunks is None:
        raise ValueError(
            "skip_empty_blocks needs block_chunks: skipping works on blocks. "
            "Set block_chunks (4 -> 256^3 at minnie65's 64^3 chunks) under raw:."
        )

    position_resolution = [float(r) for r in args.position_resolution.split("-")]

    selection = parse_cell_selection(args.cell_idx, args.cell_idxs, args.cell_ids)

    if args.cell_type is not None or selection[0] != "single":
        # Check if cloudvolume is available
        try:
            import cloudvolume
        except ImportError:
            raise ImportError(
                "cloudvolume is required for downloading specific cell types. Please install it with 'pip install cloud-volume'."
            )

        mode, cells = selection
        if mode == "single":
            cell_id, bbox = get_cell_info(
                table_name=args.cell_table_name,
                cloud_path=args.cloudpath,
                cell_type=args.cell_type,
                cell_neuron_type=args.cell_neuron_type,
                idx=cells,
                padding_voxels=args.cell_padding,
                max_size_nm=int(args.size),
                point_type=args.cell_point_type,
                output=args.output,
            )
            cell_ids = [cell_id]
        else:
            pair_kwargs = {"cell_ids": cells} if mode == "pair_ids" else {"cell_idxs": cells}
            cell_ids, bbox = get_cell_pair_info(
                table_name=args.cell_table_name,
                cloud_path=args.cloudpath,
                cell_type=args.cell_type,
                cell_neuron_type=args.cell_neuron_type,
                padding_voxels=args.cell_padding,
                max_size_nm=int(args.size),
                point_type=args.cell_point_type,
                output=args.output,
                **pair_kwargs,
            )

        surrounding = args.cell_keep_surrounding.lower() == "true"
        # where each cell can be: the nm boxes of its chunkedgraph L2 chunks.
        # Skipping is exact, so a CAVE failure costs time, never voxels: the
        # run falls back to every block for every cell and says so.
        keep_boxes_nm = None
        if skip_empty_blocks:
            try:
                keep_boxes_nm = {cell_id: l2_chunk_boxes_nm(cell_id) for cell_id in cell_ids}
            except Exception as err:
                print(
                    f"WARNING: chunkedgraph unavailable ({err}); "
                    f"fetching every block (same output, slower)"
                )
        # the block-wise image is memmapped over an unnamed file beside the
        # output: on the output's disk, per run, and gone when the run ends
        memmap_dir = None if args.block_chunks is None else Path(args.output).parent
        if memmap_dir is not None:
            memmap_dir.mkdir(exist_ok=True, parents=True)
        img, res = download_cloudvolume(
            args.cloudpath,
            args.mip,
            None,
            None,
            position_resolution=position_resolution,
            cell_ids_bbox_surrounding=(cell_ids, bbox, surrounding),
            dx=args.dx,
            block_chunks=args.block_chunks,
            memmap_dir=None if memmap_dir is None else str(memmap_dir),
            keep_boxes_nm=keep_boxes_nm,
        )
        # Written for EVERY run of this path, single cell as much as pair: the
        # masked download labels voxels 1..N, and without the sidecar
        # post_process_labeling would look those up against pt_root_id and
        # call every cell "unknown" without erroring. The surrounding download
        # does not mask, so its image already holds root ids and the empty map
        # says exactly that.
        label_map = {} if surrounding else label_map_for(cell_ids)

    else:
        # Refused here, before the try below: its bare `except:` would turn
        # this error, or any other, into a silent webknossos fallback.
        if args.block_chunks is not None:
            raise ValueError(
                "block_chunks applies to the masked cell download only; the --position "
                "download is not masked. Drop block_chunks from the config."
            )
        position = args.position.split("-")
        try:
            size = [int(args.size)] * 3
        except ValueError:
            size = [int(s) for s in args.size.split("-")]

        try:
            img,res = download_cloudvolume(
                args.cloudpath, args.mip, position, size,
                position_resolution=position_resolution, dx=args.dx
            )
        except:
            img,res = download_webknossos(args.cloudpath, args.mip, position, size)
        # no masking on this path: the block keeps whatever ids it contains,
        # so there is nothing to map back. The empty map says so, and is
        # written anyway to keep the sidecar an unconditional Snakemake output
        label_map = {}

    print(res)

    data = np2pv(img, res)
    Path(args.output).parent.mkdir(exist_ok=True, parents=True)
    data.save(args.output)

    # plain ints, never numpy scalars: root ids are ~8.6e17 and a float
    # round-trip through YAML would silently corrupt them
    path = label_map_path(args.output)
    path.write_text(yaml.safe_dump({int(k): int(v) for k, v in label_map.items()}))
    print(f"label map: {path}")


if __name__ == "__main__":
    main()