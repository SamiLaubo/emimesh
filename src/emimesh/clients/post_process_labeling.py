import os
import yaml
import pandas as pd
import argparse
from pathlib import Path
from emimesh.cave_query import get_cell_type_table
# from cave_query import get_cell_type_table
import json
import re

def get_csg_leaf_order(node, leaves=None):
    """Recursively collect leaf filenames in depth-first (left-to-right) order."""
    if leaves is None:
        leaves = []

    if isinstance(node, str):
        leaves.append(node)
    elif isinstance(node, dict):
        if "left" in node:
            get_csg_leaf_order(node["left"], leaves)
        if "right" in node:
            get_csg_leaf_order(node["right"], leaves)

    return leaves

def build_mapping_from_csg(json_path):
    """Generates a mapping dict: { ftetwild_tag: cell type }
    """
    with open(json_path, "r") as f:
        csg_tree = json.load(f)

    raw_leaves = get_csg_leaf_order(csg_tree)

    # Maintain first-appearance order of unique surface files
    unique_leaves = []
    for leaf in raw_leaves:
        if leaf not in unique_leaves:
            unique_leaves.append(leaf)

    mapping = {}
    for i, leaf in enumerate(unique_leaves):
        # Match digits before .ply (e.g. '5.ply' -> 5)
        match = re.search(r"(\d+)\.ply$", leaf)

        ftet_tag = i + 1 # Default ftetwild ordering starts at 1

        if match:
            original_marker = int(match.group(1))
            mapping[ftet_tag] = original_marker
        else:
            # Handle non-numbered surfaces like 'roi.ply'
            mapping[ftet_tag] = "roi"

    return mapping

def process_folder(stats_path, cell_type_lookup, csgtree_path, output_path):
    """
    Processes a single result folder to create cell_type_mapping.yml.
    """

    # Read the mapping from imagestatistic.yml
    with open(stats_path, 'r') as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            print(f"Error parsing YAML in {stats_path}: {e}")
            return False

    if not data or 'mapping' not in data:
        print(f"Skipping {stats_path}: No 'mapping' found in {stats_path}.")
        return False

    original_mapping = data['mapping']

    # Create the mesh_label -> cell_type mapping
    label_to_type = {}
    for cell_id, mesh_label in original_mapping.items():
        if mesh_label == 0:
            label_to_type[0] = "extracellular"
            continue

        # Convert cell_id to string for lookup
        sid = str(cell_id)
        cell_type = cell_type_lookup.get(sid, "unknown")
        label_to_type[mesh_label] = cell_type

    # Reorder the mapping based on ftetwild order
    tag_to_marker = build_mapping_from_csg(csgtree_path)

    marker_to_celltype = {}
    for tag, celltype in label_to_type.items():
        if tag in tag_to_marker:
            marker = tag_to_marker[tag]
            marker_to_celltype[marker] = celltype
    marker_to_celltype[1] = "extracellular"

    # Save the final mapping
    with open(output_path, 'w') as f:
        yaml.dump(marker_to_celltype, f, default_flow_style=False)

    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--imagestatistic_path",
        type=str,
        help="Path to the imagestatistic.yml file.")
    parser.add_argument(
        "--output_path",
        type=str,
        help="Path to the output file.")
    parser.add_argument(
        "--csgtree_path",
        type=str,
        help="Path to the csgtree.json file.")
    args = parser.parse_args()

    # 1. Load the global cell type table from CAVE or cache
    cache_path = Path(".cache/filtered_cell_table.pickle")
    if cache_path.exists():
        print(f"Loading cell type table from cache: {cache_path}")
        cell_df = pd.read_pickle(cache_path)
    else:
        print("Fetching cell type table from CAVE... This may take a moment.")
        cell_df = get_cell_type_table()

        if cell_df is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cell_df.to_pickle(cache_path)
            print(f"Saved cell type table to cache: {cache_path}")

    if cell_df is None:
        print("Error: Could not retrieve cell type table.")
        return

    # Set pt_root_id as index for fast lookup
    cell_df['pt_root_id'] = cell_df['pt_root_id'].astype(str)
    cell_type_lookup = cell_df.set_index('pt_root_id')['cell_type_basic'].to_dict()
    print(f"Loaded {len(cell_type_lookup)} cell type mappings.")

    process_folder(
        Path(args.imagestatistic_path), 
        cell_type_lookup, 
        csgtree_path=Path(args.csgtree_path),
        output_path=Path(args.output_path)
    )

    print("\nPost-processing complete.")

if __name__ == "__main__":
    main()
