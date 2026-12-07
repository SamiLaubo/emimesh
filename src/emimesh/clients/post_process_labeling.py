import os
import yaml
import pandas as pd
import argparse
from pathlib import Path
from emimesh.cave_query import get_cell_type_table
# from cave_query import get_cell_type_table
from emimesh.extract_surfaces import ECS_LABEL

def build_label_mapping(original_mapping, type_lookup):
    """
    {mesh_label: cell type} for one of the cell type columns.
    """
    mapping = {}
    for cell_id, mesh_label in original_mapping.items():
        if mesh_label == 0:
            continue  # outside the domain; the background becomes ECS_LABEL
        mapping[mesh_label] = type_lookup.get(str(cell_id), "unknown")
    mapping[ECS_LABEL] = "extracellular"
    return mapping


def process_folder(stats_path, cell_type_lookup, output_path,
                   neuron_type_lookup=None, neuron_type_output_path=None):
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

    # coarse types ("neuron", "astrocyte", ...)
    label_to_type = build_label_mapping(original_mapping, cell_type_lookup)
    with open(output_path, 'w') as f:
        yaml.dump(label_to_type, f, default_flow_style=False)

    # the same shape with the specific types ("5P-ET", "23P", ...), so the same
    # {label: type} filtering works against either file
    if neuron_type_lookup is not None and neuron_type_output_path is not None:
        label_to_neuron_type = build_label_mapping(original_mapping, neuron_type_lookup)
        with open(neuron_type_output_path, 'w') as f:
            yaml.dump(label_to_neuron_type, f, default_flow_style=False)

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
        "--neuron_type_output_path",
        type=str,
        default=None,
        help="Optional second mapping with the specific cell types (5P-ET, 23P, ...) "
             "instead of the coarse ones.")
    args = parser.parse_args()

    # Load the global cell type table from CAVE or cache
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
    # 'cell_type' is the specific type (5P-ET, 23P, BC, ...); for non-neurons it
    # is the same value as 'cell_type_basic'
    neuron_type_lookup = cell_df.set_index('pt_root_id')['cell_type'].to_dict()
    print(f"Loaded {len(cell_type_lookup)} cell type mappings.")

    process_folder(
        Path(args.imagestatistic_path),
        cell_type_lookup,
        output_path=Path(args.output_path),
        neuron_type_lookup=neuron_type_lookup,
        neuron_type_output_path=(
            Path(args.neuron_type_output_path) if args.neuron_type_output_path else None
        ),
    )

    print("\nPost-processing complete.")

if __name__ == "__main__":
    main()
