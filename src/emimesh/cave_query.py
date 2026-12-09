import json
import os

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from caveclient import CAVEclient
from cloudvolume import CloudVolume, Bbox
import urllib

# All cell types
# cell_type
# 23P          19661
# 4P           14730
# 6P-IT        11641
# 5P-IT         7904
# astrocyte     7141
# oligo         6902
# 6P-CT         6762
# BC            3320
# MC            2440
# microglia     2414
# 5P-ET         2167
# BPC           1484
# OPC           1477
# 5P-NP          958
# pericyte       845
# NGC            621


######################################################################
### See: https://tutorial.microns-explorer.org/annotation-tables.html
#
# Cell Type	    Subclass	    Description
# ---------------------------------------------------------------
# 23P	        Excitatory	    Layer 2/3 cells
# 4P	        Excitatory	    Layer 4 cells
# 5P-IT	        Excitatory	    Layer 5 intratelencephalic cells
# 5P-ET	        Excitatory	    Layer 5 extratelencephalic cells
# 5P-NP	        Excitatory	    Layer 5 near-projecting cells
# 6P-IT	        Excitatory	    Layer 6 intratelencephalic cells
# 6P-CT	        Excitatory	    Layer 6 corticothalamic cells
# BC	        Inhibitory	    Basket cell
# BPC	        Inhibitory	    Bipolar cell.
# MC	        Inhibitory	    Martinotti cell.
#
# OPC	        Non-neuronal	Oligodendrocyte precursor cell
# astrocyte	    Non-neuronal	Astrocyte
# microglia	    Non-neuronal	Microglia
# pericyte	    Non-neuronal	Pericyte
# oligo	        Non-neuronal	Oligodendrocyte
######################################################################



def get_cell_type_table(table_name="aibs_metamodel_celltypes_v661"):
    """
    Query cell types using CAVEclient and add is_neuron column.
    """
    # Initialize the client (using standard MICrONS datastack)
    client = CAVEclient("minnie65_public")

    # Query the specified table
    try:
        df = client.materialize.query_table(
            table_name, 
            select_columns=['pt_root_id', 'pt_position', 'classification_system', 'cell_type']
        )

        # Create a new column with neuron, astrocyte, ...
        def classify(row):
            if row['classification_system'] != 'nonneuron':
                return 'neuron'
            else:
                return row['cell_type']

        df['cell_type_basic'] = df.apply(classify, axis=1)

        return df.drop_duplicates('pt_root_id', keep=False)
    except Exception as e:
        print(f"Error querying table {table_name}: {e}")
        return None

def filter_df_by_bbox(df, cloud_path="precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300"):
    """
    Filters a CAVEclient dataframe, removing rows where 'pt_position'
    is outside the specified bounding box of the cloud volume.
    Because segmentation data is a subset of the full volume.

    Args:
        df (pd.DataFrame): The dataframe containing a 'pt_position' column.
        cloud_path (str): The path to the cloud volume.

    Returns:
        pd.DataFrame: A new dataframe containing only the rows within the bounding box.
    """
    if 'pt_position' not in df.columns:
        raise ValueError("Dataframe must contain a 'pt_position' column.")

    # Convert the list of coordinates in 'pt_position' into a 2D numpy array
    # Shape will be (N, 3) where N is the number of rows
    coords = np.array(df['pt_position'].tolist())

    # Extract minimum and maximum points from the Bbox
    bbox = CloudVolume(cloud_path, use_https=True, mip=0, bounded=True).bounds
    min_pt = bbox.minpt + 1000  # Add padding to avoid edge cases
    max_pt = bbox.maxpt - 1000

    # Correct for different subvolume and reslution
    min_pt[:2] *= 2
    max_pt[:2] *= 2

    # Create boolean masks for X, Y, and Z axes
    in_x = (coords[:, 0] >= min_pt[0]) & (coords[:, 0] <= max_pt[0])
    in_y = (coords[:, 1] >= min_pt[1]) & (coords[:, 1] <= max_pt[1])
    in_z = (coords[:, 2] >= min_pt[2]) & (coords[:, 2] <= max_pt[2])

    # Combine masks to find points that satisfy all three conditions
    inside_mask = in_x & in_y & in_z

    # Return the filtered dataframe
    return df[inside_mask].reset_index(drop=True)

def filter_df_by_proofread_cells(df, proofread_status=["axon_fully_extended"], cloud_path="minnie65_public"):
    """
    Filters the dataframe:
    - Neurons are kept only if they are found in the proofreading_status_and_strategy table.
    - Non-neurons are always kept.

    Args:
        df (pd.DataFrame): The dataframe to filter. Must contain 'pt_root_id' and 'cell_type_basic'.
        proofread_status (list): List of statuses to keep (e.g., ["axon_fully_extended"]).
        cloud_path (str): CAVE client path.

    Returns:
        pd.DataFrame: Filtered dataframe.
    """
    if 'pt_root_id' not in df.columns:
        raise ValueError("Dataframe must contain a 'pt_root_id' column.")
    if 'cell_type_basic' not in df.columns:
        raise ValueError("Dataframe must contain a 'cell_type_basic' column.")

    client = CAVEclient(cloud_path)

    try:
        # Query the proofreading status table for matching root IDs
        proofread_df = client.materialize.query_table(
            "proofreading_status_and_strategy",
            select_columns=['pt_root_id'],
            filter_in_dict={"strategy_axon": proofread_status}
        )
        proofread_root_ids = set(proofread_df['pt_root_id'].tolist())
    except Exception as e:
        print(f"Error querying proofreading table: {e}")
        return df

    # Keep if (not a neuron) OR (is a neuron AND is proofread)
    is_neuron = (df['cell_type_basic'] == 'neuron')
    is_proofread = df['pt_root_id'].isin(proofread_root_ids)

    mask = (~is_neuron) | (is_neuron & is_proofread)

    return df[mask].reset_index(drop=True)
    
# One skeleton per cell per machine, in NANOMETRES. Same files, same units and
# same directory that scripts/find_neuron_pairs.py already writes while ranking
# pairs, so ranking a pair and then downloading it costs one CAVE query, not
# two. Relative, like .cache/filtered_cell_table.pickle above: both resolve
# against the directory snakemake runs in.
#
# Stale entries are NOT detected. A cell whose segmentation has been re-proofread
# keeps the skeleton it was first queried with; delete the file (or the whole
# directory) when the segmentation moves on.
SKELETON_CACHE = ".cache/skeletons"


def skeleton_vertices_voxels(cell_id, cloud_path="minnie65_public"):
    """The cell's skeleton vertices in viewer voxels, (4,4,40) nm.

    Split out of skeleton_bounding_box so the pair path can measure how much of
    a skeleton the bounding box clips away without downloading it a second time.

    Reads SKELETON_CACHE before querying CAVE. That is what lets a download run
    while the skeleton service is down, which it was on 2026-12-09: materialize
    returned 503, so skeletoncache's own CAVEclient could not resolve a version
    and every get_skeleton returned 500.
    """
    cached = Path(SKELETON_CACHE) / f"{int(cell_id)}.npy"

    client = CAVEclient(cloud_path)
    # Needed on both paths, and served by `info`, which is a different service
    # from the two that fail together above.
    resolution = np.array(client.info.viewer_resolution())

    if cached.exists():
        return np.load(cached) / resolution

    skel_dict = client.skeleton.get_skeleton(cell_id, output_format='dict')
    vertices_nm = np.asarray(skel_dict["vertices"])
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.save(cached, vertices_nm)
    return vertices_nm / resolution


# L2 node ids per root id, beside SKELETON_CACHE. Unlike a skeleton, never
# stale: a root id is immutable (an edit makes a NEW root id), so the set of its
# L2 nodes never changes.
L2_CACHE = ".cache/l2"


def l2_chunk_boxes_nm(cell_id, cloud_path="minnie65_public"):
    """nm boxes [lo, hi) of the graph chunks that hold a piece of the cell: one
    per chunk with an L2 node of the root. Every voxel of the cell lies in one
    of them (download_blocks' docstring has the argument), which is what lets
    the masked download skip the other blocks and still be exact.

    The graph layout - id bits, chunk size, offset, and whether chunks start at
    that offset - is read from the chunkedgraph's segmentation_info, where
    cloudvolume's graphene metadata reads it, never hard-coded. The L2 ids are
    read from L2_CACHE before get_leaves is asked, and cached only once they
    decode. The layout is NOT cached: every call asks the chunkedgraph for
    segmentation_info, so with the chunkedgraph down even a cached cell raises
    here and the client fetches every block (same output, slower).

    No L2 node, or a node of another layer, raises: "I do not know where the
    cell is" must not become "the cell is empty". The client turns any error
    here into a full sweep.

    Returns (n, 2, 3) int64.
    """
    from emimesh.download_blocks import chunk_boxes_nm, decode_chunk_positions

    client = CAVEclient(cloud_path)
    info = client.chunkedgraph.segmentation_info
    graph = info["graph"]
    layer_bits = int(graph.get("n_bits_for_layer_id", 8))
    spatial_bits = int(graph["spatial_bit_masks"]["2"])

    cached = Path(L2_CACHE) / f"{int(cell_id)}.npy"
    if cached.exists():
        ids = np.load(cached)
        positions = decode_chunk_positions(ids, layer_bits, spatial_bits)
    else:
        ids = np.asarray(client.chunkedgraph.get_leaves(int(cell_id), stop_layer=2), dtype=np.uint64)
        if len(ids) == 0:
            raise ValueError(f"the chunkedgraph has no L2 node for root {int(cell_id)}")
        positions = decode_chunk_positions(ids, layer_bits, spatial_bits)
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.save(cached, ids)

    # base voxels of the graph: the segmentation's watershed mip (cv_mip)
    base = info["scales"][int(graph.get("cv_mip", 0))]
    offset = base["voxel_offset"] if info.get("chunks_start_at_voxel_offset", False) else (0, 0, 0)
    # several L2 nodes of one root in one chunk (pieces not connected inside it) are one box
    return chunk_boxes_nm(np.unique(positions, axis=0), graph["chunk_size"], offset, base["resolution"])


def skeleton_bounding_box(cell_id, cloud_path="minnie65_public", padding_voxels=20,
                          vertices_voxels=None):
    """
    Download the skeleton for a given cell ID and create a bounding box.
    See: https://tutorial.microns-explorer.org/quickstart_notebooks/07-cave-download-skeleton.html

    vertices_voxels: pass an already-downloaded skeleton to skip the query.
    """

    if vertices_voxels is None:
        vertices_voxels = skeleton_vertices_voxels(cell_id, cloud_path)

    # Find the minimum and maximum coordinates across all X, Y, Z vertices
    min_coords = np.floor(np.min(vertices_voxels, axis=0)).astype(int)
    max_coords = np.ceil(np.max(vertices_voxels, axis=0)).astype(int)
    
    # Add padding to capture the whole cell volume safely
    min_coords -= padding_voxels
    max_coords += padding_voxels

    # Create the Bounding Box
    bbox = Bbox(min_coords, max_coords, unit="vx")
    
    return bbox

def get_skeleton_point(cell_id, point_type, cloud_path="minnie65_public"):
    """
    Find a specific point in the cell skeleton based on the point_type.
    Point types: 'soma', 'branch', 'segment', 'end'.
    Returns the coordinate in voxels.
    """
    client = CAVEclient(cloud_path)
    skel_dict = client.skeleton.get_skeleton(cell_id, output_format='dict')
    vertices = np.array(skel_dict["vertices"])
    edges = np.array(skel_dict["edges"])
    resolution = np.array(client.info.viewer_resolution())

    print(f"Skeleton for cell_id {cell_id} has {len(vertices)} vertices and {len(edges)} edges. Getting point type '{point_type}'.")

    if point_type == 'end':
        # Furthest vertex from the root
        root_pos = vertices[0]
        dists = np.linalg.norm(vertices - root_pos, axis=1)
        best_idx = np.argmax(dists)
        point_nm = vertices[best_idx]

    elif point_type == 'branch':
        # Degree >= 3
        deg = np.bincount(edges.flatten(), minlength=len(vertices))
        branch_indices = np.where(deg >= 3)[0]
        if branch_indices.size == 0:
            point_nm = vertices[0]
            print(f"No branch points found for cell_id {cell_id}. Using root position as fallback.")
        else:
            # Pick the branch point closest to the radius between the root and the furthest point
            root_pos = vertices[0]
            furthest_pos = vertices[np.argmax(np.linalg.norm(vertices - root_pos, axis=1))]
            mid_radius = np.linalg.norm(furthest_pos - root_pos)

            branch_vertices = vertices[branch_indices]

            radiuses = np.linalg.norm(branch_vertices - root_pos, axis=1)
            point_nm = branch_vertices[np.argmax(radiuses - mid_radius)]  # Closest to the mid radius
            
    elif point_type == 'segment':
        # Degree == 2
        deg = np.bincount(edges.flatten(), minlength=len(vertices))
        segment_indices = np.where(deg <= 2)[0]
        if segment_indices.size == 0:
            point_nm = vertices[0]
            print(f"No segment points found for cell_id {cell_id}. Using root position as fallback.")
        else:
            # Pick the segment point closest to the radius between the root and the furthest point
            root_pos = vertices[0]
            furthest_pos = vertices[np.argmax(np.linalg.norm(vertices - root_pos, axis=1))]
            mid_radius = np.linalg.norm(furthest_pos - root_pos)
            
            segment_vertices = vertices[segment_indices]
            
            radiuses = np.linalg.norm(segment_vertices - root_pos, axis=1)
            point_nm = segment_vertices[np.argmin(radiuses - mid_radius)]  # Closest to the mid radius

    else: # 'soma' or default
        point_nm = vertices[0]
        print(f"{point_type} not implemented for cell_id {cell_id}. Using root position as soma point.")

    return point_nm / resolution

def get_valid_bbox(
        cell_id, 
        cell_center, 
        padding_voxels=20, 
        max_size_nm=100,
        cloud_path="precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300",
        verbose=False
    ):

    # Org res (4,4,40) nm
    bbox_skeleton = skeleton_bounding_box(cell_id, padding_voxels=padding_voxels)
    if verbose:
        print(f"Skeleton bounding box volume size (x,y,z): {bbox_skeleton.size3()} or {bbox_skeleton.size3() * np.array([4,4,40])} nm^3. Not used!")

    # Bbox max size around cell center
    # Org res (4,4,40) nm for minnie65
    # max size nm to voxel conversion
    max_size_voxels = np.array([max_size_nm, max_size_nm, max_size_nm]) / np.array([4,4,40])
    bbox_centered_max = Bbox(cell_center - max_size_voxels // 2, cell_center + max_size_voxels // 2, unit="vx")

    # Bbox for segmentation data
    # CV seg res (8,8,40) nm for
    bbox_seg = CloudVolume(cloud_path, use_https=True, mip=0, bounded=True).bounds
    
    # Fix resolution in x and y directions for segmentation data
    # CV res (4,4,40) nm
    bbox_seg.minpt[:2] *= 2
    bbox_seg.maxpt[:2] *= 2

    # Intersection of the three bounding boxes to ensure we stay within the segmentation data bounds
    # Print volume loss from intersection
    if verbose:
        print("Starting from bbox from skeleton with volume size (x,y,z):", bbox_skeleton.size3())
    
    bbox = Bbox.intersection(bbox_skeleton, bbox_centered_max)
    if verbose:
        print(f"Volume after intersection with centered max bbox: {bbox.size3()}")
    
    bbox = Bbox.intersection(bbox, bbox_seg)
    if verbose:
        print(f"Final volume after intersection with segmentation bbox: {bbox.size3()}")

    print(f"Bounding box {bbox}\n With volume {bbox.size3()} ({bbox.size3() * np.array([4,4,40]) * 1e-3} mum^3)")

    return bbox

def pair_valid_bbox(bbox_a, bbox_b, pair_center, max_size_nm, bbox_seg):
    """Bounding box of a cell pair: the same three-way intersection as
    get_valid_bbox, with the union of the two skeleton boxes in place of the
    single one, and the max_size cube centred on the pair rather than on
    either cell.

    All boxes and pair_center are in MICrONS viewer voxels, (4,4,40) nm.
    bbox_seg is the segmentation bounds, already resolution-corrected by the
    caller (get_valid_bbox doubles x and y itself; this function does not,
    so the pair and single-cell paths can share one corrected box).
    """
    bbox_union = Bbox.expand(bbox_a, bbox_b)

    # Org res (4,4,40) nm for minnie65
    max_size_voxels = np.array([max_size_nm, max_size_nm, max_size_nm]) / np.array([4, 4, 40])
    bbox_centered_max = Bbox(
        pair_center - max_size_voxels // 2, pair_center + max_size_voxels // 2, unit="vx"
    )

    bbox = Bbox.intersection(bbox_union, bbox_centered_max)
    bbox = Bbox.intersection(bbox, bbox_seg)

    return bbox


def skeleton_inside_fraction(vertices_voxels, bbox):
    """Fraction of a cell's skeleton vertices that survive the bbox clip.

    This is the whole-cell check: a pair whose box cuts one cell in half looks
    exactly like a pair of whole cells once it is meshed. 0.0 for an empty
    vertex array, and for a cell the box misses entirely.
    """
    vertices_voxels = np.asarray(vertices_voxels, dtype=np.float64)
    if vertices_voxels.size == 0:
        return 0.0

    inside = np.all(
        (vertices_voxels >= np.asarray(bbox.minpt)) & (vertices_voxels <= np.asarray(bbox.maxpt)),
        axis=1,
    )
    return float(np.count_nonzero(inside) / len(inside))


def write_clipping_report(output_folder, fractions, threshold=0.95):
    """Record how much of each cell's skeleton survived the bounding box.

    fractions: {cell_id: fraction in [0, 1]} from skeleton_inside_fraction.
    Writes clipping_report.yml next to neuroglancer_link.txt and returns the
    [(cell_id, fraction)] below threshold, warning on each. A deliberately
    cropped pair is legitimate, so this warns and never raises - but a pair
    that is silently half a cell is the failure this exists to catch.
    """
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    report = {int(cell_id): float(f) for cell_id, f in fractions.items()}
    with open(os.path.join(output_folder, "clipping_report.yml"), "w") as f:
        yaml.dump(report, f, default_flow_style=False)

    below = [(cell_id, f) for cell_id, f in fractions.items() if f < threshold]
    for cell_id, f in below:
        print(
            f"WARNING: only {f:.1%} of cell {cell_id}'s skeleton is inside the bounding box "
            f"(threshold {threshold:.0%}). The mesh will hold a cropped cell, not a whole one. "
            f"Raise 'size' or pick a closer pair."
        )
    return below


def neuroglancer_state(position, cell_ids):
    """Neuroglancer state JSON showing every cell of cell_ids at position.

    position is in (4,4,40) nm voxels. The ids go in as strings, which is both
    what neuroglancer expects and what keeps a ~8.6e17 root id exact through
    JSON (a JSON number would round-trip through a double).
    """
    x, y, z = position
    segments = [str(int(cell_id)) for cell_id in cell_ids]
    return {
        "dimensions": {
            "x": [4e-09,"m"],
            "y": [4e-09,"m"],
            "z": [4e-08,"m"]
        },
        "position": [int(x), int(y), int(z)],
        "crossSectionScale": 7.0,
        "projectionOrientation": [-0.9,0.1,0.3,-0.1],
        "projectionScale": 40000,
        "layers": [
            {
            "type": "image",
            "source": {
                "url": "precomputed://https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/em",
                "subsources": {"default": True},
                "enableDefaultSubsources": False
            },
            "tab": "source",
            "shaderControls": {"normalized": {"range": [86,172]}},
            "name": "img65"
            },
            {
            "type": "segmentation",
            "source": "precomputed://https://storage.googleapis.com/iarpa_microns/minnie/minnie65/seg_m1300",
            "tab": "segments",
            "annotationColor": "#8f8f8a",
            "selectedAlpha": 0.41,
            "notSelectedAlpha": 0.06,
            "segments": segments,
            "segmentQuery": " ".join(segments),
            "colorSeed": 1689220695,
            "name": "seg65"
            },
        ],
        "showAxisLines": False,
        "showSlices": False,
        "selectedLayer": {
            "visible": True,
            "layer": "seg65"
        },
        "layout": {
            "type": "xy-3d",
            "orthographicProjection": True
        }
    }

def cell_url(x, y, z, cell_id, output_folder=None):
    """Generate url to neuroglancer for the specific neuron, or for a pair.

    cell_id: one id, or a list of them - a pair comes out as a single link with
    both cells selected.
    output_folder (str, optional): Save url to file in folder. Defaults to None.
    """
    cell_ids = cell_id if isinstance(cell_id, (list, tuple, np.ndarray)) else [cell_id]
    state_json = neuroglancer_state([x, y, z], cell_ids)

    json_str = json.dumps(state_json, separators=(',', ':'))
    encoded_json = urllib.parse.quote(json_str)
    full_url = f"https://neuroglancer-demo.appspot.com/#!{encoded_json}"
    api_url = f"https://da.gd/s?url={urllib.parse.quote(full_url)}"
    
    try:
        req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            url = response.read().decode('utf-8').strip()
            
    except Exception as e:
        print(f"Shortener failed: {e}")
        url = full_url  # Fallback to the long URL if the API fails

    ids_str = ", ".join(str(int(i)) for i in cell_ids)
    print(f"Neuroglancer link for cell {ids_str}: {url}")

    if output_folder is not None:
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        output_file = os.path.join(output_folder, f"neuroglancer_link.txt")
        with open(output_file, 'w') as f:
            f.write(f"Cell ID: {ids_str}\n")
            f.write(f"Neuroglancer link: {url}\n")

def cached_cell_table(table_name, cloud_path):
    """The cell type table, filtered to the segmentation bounds, cached on disk.

    The cache key is the path alone, not the table name: a run that changes
    cell_table_name must clear .cache/filtered_cell_table.pickle. That is the
    behaviour this was extracted from, kept as-is.
    """
    if os.path.exists(".cache/filtered_cell_table.pickle"):
        return pd.read_pickle(".cache/filtered_cell_table.pickle")

    # Filter the dataframe for out of bounds of cloud volume bounds
    df = get_cell_type_table(table_name)
    df = filter_df_by_bbox(df, cloud_path)

    Path(".cache").mkdir(parents=True, exist_ok=True)
    df.to_pickle(".cache/filtered_cell_table.pickle")
    return df


def segmentation_bbox(cloud_path):
    """Segmentation bounds in viewer voxels, (4,4,40) nm.

    CloudVolume reports them at the segmentation's own mip 0, (8,8,40) nm, so x
    and y double. get_valid_bbox does the same correction inline for the
    single-cell path; keep the two in step.
    """
    bbox_seg = CloudVolume(cloud_path, use_https=True, mip=0, bounded=True).bounds
    bbox_seg.minpt[:2] *= 2
    bbox_seg.maxpt[:2] *= 2
    return bbox_seg


def get_cell_info(
        table_name="aibs_metamodel_celltypes_v661",
        cloud_path="precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300",
        cell_type="neuron",
        cell_neuron_type=None,
        idx=0,
        padding_voxels=100,
        max_size_nm=100_000,
        point_type="soma",
        output="data.xdmf"
    ):
    """
    Get information about a specific cell from the specified table.
    """
    df = cached_cell_table(table_name, cloud_path)

    # Extract one cell
    if cell_type == "neuron" and cell_neuron_type is not None:
        print(f"Filtering for specific neuron type: {cell_neuron_type}")
        cell_df = df[df['cell_type'] == cell_neuron_type]
    else:
        print(f"Filtering for cell type: {cell_type}")
        cell_df = df[df['cell_type_basic'] == cell_type]
    if idx >= len(cell_df):
        raise IndexError(f"Index {idx} is out of bounds for cell type '{cell_type}' with {len(cell_df)} entries.")

    # Get info for one cell
    cell_id = cell_df["pt_root_id"].values[idx].astype(np.uint64)
    _cell_type = cell_df["cell_type"].values[idx]

    print(f"Cell ID: {cell_id} with type {_cell_type} at index {idx} from table '{table_name}'.")
    print(f"Cell position (pt_position): {cell_df['pt_position'].values[idx]}")

    # Print and save neuroglancer link for the cell
    x, y, z = cell_df['pt_position'].values[idx]
    cell_url(x, y, z, cell_id, Path(output).parent)

    # Determine center based on point_type
    if point_type == "soma" or cell_type != "neuron":
        cell_center = cell_df["pt_position"].values[idx]
    else:
        cell_center = get_skeleton_point(cell_id, point_type)

    # bbox in (4,4,40) nm resolution
    bbox = get_valid_bbox(
        cell_id,
        cell_center,
        padding_voxels=padding_voxels,
        max_size_nm=max_size_nm,
        cloud_path=cloud_path
    )

    print(f'Final bounding box coordinates: {bbox.minpt} to {bbox.maxpt} in voxels.')
    
    return cell_id, bbox


def get_cell_pair_info(
        table_name="aibs_metamodel_celltypes_v661",
        cloud_path="precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300",
        cell_ids=None,
        cell_idxs=None,
        cell_type=None,
        cell_neuron_type=None,
        padding_voxels=100,
        max_size_nm=100_000,
        point_type="soma",
        output="data.xdmf"
    ):
    """
    Resolve a pair of cells and the bounding box that holds both of them whole.

    Exactly one of:
        cell_ids  -> two MICrONS root ids, the reproducible form
        cell_idxs -> two indices into the same type-filtered table get_cell_info
                     indexes into, so cell_type / cell_neuron_type matter only here

    The box is the union of the two skeleton boxes, capped by a max_size_nm cube
    centred on the midpoint of the pair (not on either cell) and clipped to the
    segmentation. Writes clipping_report.yml beside the neuroglancer link: a box
    that crops one cell is the failure this pathway is most likely to hide.

    Returns (cell_ids, bbox) with cell_ids a list of two np.uint64.
    """
    if (cell_ids is None) == (cell_idxs is None):
        raise ValueError("get_cell_pair_info needs exactly one of cell_ids and cell_idxs")

    df = cached_cell_table(table_name, cloud_path)

    if cell_idxs is not None:
        if len(cell_idxs) != 2:
            raise ValueError(f"cell_idxs must name two cells, got {len(cell_idxs)}")
        if cell_type == "neuron" and cell_neuron_type is not None:
            print(f"Filtering for specific neuron type: {cell_neuron_type}")
            cell_df = df[df['cell_type'] == cell_neuron_type]
        else:
            print(f"Filtering for cell type: {cell_type}")
            cell_df = df[df['cell_type_basic'] == cell_type]
        for idx in cell_idxs:
            if idx >= len(cell_df):
                raise IndexError(f"Index {idx} is out of bounds for cell type '{cell_type}' with {len(cell_df)} entries.")
        cell_ids = [cell_df["pt_root_id"].values[idx].astype(np.uint64) for idx in cell_idxs]
    else:
        if len(cell_ids) != 2:
            raise ValueError(f"cell_ids must name two cells, got {len(cell_ids)}")
        if cell_ids[0] == cell_ids[1]:
            raise ValueError(f"cell_ids names the same cell twice: {cell_ids[0]}. A cell cannot be its own partner.")
        cell_ids = [np.uint64(cell_id) for cell_id in cell_ids]

    # soma positions and skeletons; one skeleton download per cell, reused for
    # both the bounding box and the clipping fraction
    centers = []
    vertices = {}
    for cell_id in cell_ids:
        row = df[df["pt_root_id"] == cell_id]
        if len(row) == 0:
            raise ValueError(
                f"Cell {cell_id} is not in table '{table_name}' within the segmentation bounds. "
                f"Check the id, or delete .cache/filtered_cell_table.pickle if the table changed."
            )
        print(f"Cell ID: {cell_id} with type {row['cell_type'].values[0]} from table '{table_name}'.")

        vertices[int(cell_id)] = skeleton_vertices_voxels(cell_id)
        if point_type == "soma":
            centers.append(np.asarray(row["pt_position"].values[0], dtype=np.float64))
        else:
            centers.append(np.asarray(get_skeleton_point(cell_id, point_type), dtype=np.float64))

    pair_center = np.mean(centers, axis=0)
    print(f"Pair center (midpoint of the two {point_type} points): {pair_center}")

    bboxes = [
        skeleton_bounding_box(cell_id, padding_voxels=padding_voxels,
                              vertices_voxels=vertices[int(cell_id)])
        for cell_id in cell_ids
    ]
    bbox = pair_valid_bbox(
        bboxes[0], bboxes[1], pair_center, max_size_nm, segmentation_bbox(cloud_path)
    )

    print(f"Bounding box {bbox}\n With volume {bbox.size3()} ({bbox.size3() * np.array([4,4,40]) * 1e-3} mum^3)")

    fractions = {
        int(cell_id): skeleton_inside_fraction(vertices[int(cell_id)], bbox) for cell_id in cell_ids
    }
    write_clipping_report(Path(output).parent, fractions)

    # A fraction of 0 is not a crop, it is a miss: Bbox.expand is the box AROUND
    # the two cells, so a max_size cap that is small against their separation
    # carves a slab out of the empty space BETWEEN them. Stop here - the next
    # step is the download, and failing there reports a missing cell id, which
    # points at the wrong cause.
    missing = [cell_id for cell_id, f in fractions.items() if f == 0.0]
    if missing:
        # centers are in (4,4,40) nm voxels
        separation_nm = np.linalg.norm((centers[0] - centers[1]) * np.array([4, 4, 40]))
        raise ValueError(
            f"The pair bounding box contains none of cell {missing}. The two {point_type} "
            f"points are {separation_nm * 1e-3:.0f} um apart while size is "
            f"{max_size_nm * 1e-3:.0f} um: raise size to cover both, or pick a closer "
            f"pair with scripts/find_neuron_pairs.py."
        )

    # one link showing both cells, centred on the pair
    x, y, z = (int(c) for c in pair_center)
    cell_url(x, y, z, cell_ids, Path(output).parent)

    return cell_ids, bbox


if __name__ == "__main__":
    # Show count of neurons and non-neurons in the table
    df = get_cell_type_table()
    if df is not None:
        # Print count of different cell types
        print("Cell type counts:")
        print(df['cell_type_basic'].value_counts())
        print("Detailed cell type counts:")
        print(df['cell_type'].value_counts())