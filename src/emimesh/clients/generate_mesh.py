import json
import pyvista as pv
import argparse
import numpy as np
from emimesh.generate_mesh import mesh_surfaces

def get_values(d):
    for v in d.values():
        if isinstance(v, dict):
            yield from get_values(v)
        else:
            yield v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csgtree",
        help="path to csgtree file",
        type=str,
    )
    parser.add_argument(
        "--envelopsize",
        help="absolut size of fTetWild surface envelop (in nm)",
        type=float,
    )
    parser.add_argument(
        "--stopquality", help="fTetWild mesh quality score", type=float, default=10
    )
    parser.add_argument(
        "--output",
        help="output filename",
        type=str,
    )
    parser.add_argument(
        "--max_threads", help="max number of threads", type=int, default=1
    )

    args = parser.parse_args()
    with open(args.csgtree) as f:
        csgtree = json.load(f)
    surfs = [surf for surf in get_values(csgtree) if "ply" in surf]
    roifile = [s for s in surfs if "roi.ply" in s][0]
    roi = pv.read(roifile)
    diag = np.sqrt(3) * roi.volume ** (1 / 3)
    abs_eps = args.envelopsize
    volmesh = mesh_surfaces(
        args.csgtree,
        eps=abs_eps / diag,
        stop_quality=args.stopquality,
        max_threads=args.max_threads,
    )
    pv.save_meshio(args.output, volmesh)
    print(volmesh.array_names)


if __name__ == "__main__":
    main()

# import json
# import os
# import tempfile
# import argparse
# import numpy as np
# import pyvista as pv
# from emimesh.generate_mesh import mesh_surfaces


# def fix_csgtree_priority(tree):
#     """
#     Ensures cell subdomains take evaluation priority over roi.ply.
#     Swaps union children so cells are on the left and roi.ply is on the right.
#     """
#     if not isinstance(tree, dict):
#         return tree

#     op = tree.get("operation")
#     left = fix_csgtree_priority(tree.get("left"))
#     right = fix_csgtree_priority(tree.get("right"))

#     # If this is a union where roi.ply is on the left, move roi.ply to the right
#     if op == "union":
#         is_left_roi = isinstance(left, str) and "roi.ply" in left
#         if is_left_roi:
#             left, right = right, left  # Swap children

#     return {"operation": op, "left": left, "right": right}


# def get_values(d):
#     for v in d.values():
#         if isinstance(v, dict):
#             yield from get_values(v)
#         else:
#             yield v


# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--csgtree", help="path to csgtree file", type=str)
#     parser.add_argument("--envelopsize", help="absolut size of fTetWild surface envelop (in nm)", type=float)
#     parser.add_argument("--stopquality", help="fTetWild mesh quality score", type=float, default=10)
#     parser.add_argument("--output", help="output filename", type=str)
#     parser.add_argument("--max_threads", help="max number of threads", type=int, default=1)

#     args = parser.parse_args()

#     # 1. Load CSG tree JSON
#     with open(args.csgtree) as f:
#         raw_csgtree = json.load(f)

#     # 2. Fix priority order so cells get tagged before ROI
#     csgtree = fix_csgtree_priority(raw_csgtree)
#     print("[INFO] CSG tree reordered: cell tags prioritized over ROI.")

#     # 3. Write reordered CSG tree to a temporary file
#     with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp_file:
#         json.dump(csgtree, tmp_file, indent=2)
#         clean_csg_path = tmp_file.name

#     try:
#         surfs = [surf for surf in get_values(csgtree) if "ply" in surf]
#         roifile = [s for s in surfs if "roi.ply" in s][0]
#         roi = pv.read(roifile)
#         diag = np.sqrt(3) * roi.volume ** (1 / 3)
#         abs_eps = args.envelopsize

#         # Generate volume mesh with updated tree
#         volmesh = mesh_surfaces(
#             clean_csg_path,
#             eps=abs_eps / diag,
#             stop_quality=args.stopquality,
#             max_threads=args.max_threads,
#         )

#         pv.save_meshio(args.output, volmesh)
#         print("Mesh saved successfully!")
#         print("Array names in output:", volmesh.array_names)

#     finally:
#         if os.path.exists(clean_csg_path):
#             os.remove(clean_csg_path)


# if __name__ == "__main__":
#     main()