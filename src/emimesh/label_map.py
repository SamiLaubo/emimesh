"""Putting the root ids back into process_image's label mapping.

The raw label image carries small sequential labels (1..N) rather than MICrONS
root ids, because a pair box is ~6.6e9 voxels at mip 4 and uint64 labels cost
52 GB of that for two bits of information. The root ids travel alongside it in
a sidecar instead.

They have to arrive: clients/post_process_labeling.build_label_mapping reads
imagestatistic.yml's "mapping", treats its keys as cell ids and looks them up
against pt_root_id. Small labels there would make every cell "unknown" with no
error at all.

This module is separate from clients/process_image_data.py on purpose: that
file is unmodified from upstream emimesh, and keeping the logic out of it
leaves a future `git merge upstream/main` with an import and two lines to
resolve instead of a rewrite.
"""

from pathlib import Path

import yaml

__all__ = ["compose_label_map", "load_label_map", "translate_operation_labels"]


def label_map_path(image_path):
    """The sidecar that belongs to an image: same folder, same stem.

    clients/download_data.py writes it here and the Snakefile declares it as a
    second output, so all three agree on one rule.
    """
    image_path = Path(image_path)
    return image_path.with_name(f"{image_path.stem}_label_map.yml")


def load_label_map(image_path, explicit=None):
    """The sidecar for image_path, found without being told where it is.

    explicit: an override (the --label_map flag); used as given when set.

    Falling back to the neighbour matters because running
    emi-process-image-data by hand - to try a different `operation:` against
    an already-downloaded volume - is the obvious workflow and passes no
    --label_map. Without the fallback that run would silently label every
    cell "unknown". An image with no sidecar beside it (pre-branch volumes,
    the --position path) gives {}, which composes to a no-op.
    """
    path = Path(explicit) if explicit else label_map_path(image_path)
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text()) or {}
    # YAML can hand back string keys; these are compared against voxel values
    return {int(k): int(v) for k, v in loaded.items()}


def translate_operation_labels(operations, label_map):
    """Rewrite root ids in operation arguments into the image's own labels.

    process_image remaps every operation kwarg whose name contains "label"
    through its internal table, which is keyed by whatever labels the image
    carries - now the small ones. A root id written in a config is therefore
    not found and is dropped WITHOUT a word, which is far worse than it
    sounds: `dilate labels='[root]'` quietly becomes a no-op, and `ncells
    keep_cell_labels='[root]'` ends up keeping the largest label, which is the
    background, and zeroes the entire volume. Both of those worked before the
    image stopped carrying root ids, so translating here is what keeps that
    promise.

    An empty label_map means the image already holds root ids
    (cell_keep_surrounding: true, or the --position path) and nothing is
    rewritten. An id that is not in the map is left alone, so it is dropped by
    process_image exactly as it was before - never silently aimed at a
    different cell.
    """
    if not operations or not label_map:
        return operations

    inverse = {root_id: label for label, root_id in label_map.items()}
    translated = []
    for op in operations:
        # op is [name, "key=value", ...] as argparse collected it
        out = [op[0]]
        for arg in op[1:]:
            key, sep, value = arg.partition("=")
            if sep and "label" in key:
                ids = yaml.safe_load(value.strip(" '"))
                if isinstance(ids, list):
                    value = str([inverse.get(int(i), i) for i in ids])
            out.append(f"{key}{sep}{value}")
        translated.append(out)
    return translated


def compose_label_map(label_map, combinedmap):
    """process_image's mapping, re-keyed from small labels to root ids.

    label_map: {small_label: root_id}, the sidecar written beside raw.vti.
        Empty means the image already holds root ids (cell_keep_surrounding:
        true does no masking), and combinedmap comes back untouched.
    combinedmap: {input_label: output_label} as process_image returns it,
        keyed by whatever labels were in the raw image.

    A label absent from combinedmap was removed by the operations (a cell
    wholly eaten by removeislands, say) and is absent from the result too.
    Keys that are not cells - combinedmap carries 0 -> 0 for the background -
    pass through unchanged.
    """
    return {label_map.get(k, k): v for k, v in combinedmap.items()}
