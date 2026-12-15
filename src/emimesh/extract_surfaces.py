"""
Multi-label surface of the processed label image: the background becomes the
ECS, then imagemesh's surface nets with constrained smoothing
(or volume-preserving fairing, method="fair").
"""

import numpy as np
import pyvista as pv
from imagemesh.surface import extract_surface as extract_label_surface

ECS_LABEL = 1


def prepare_labels(imggrid, inplace=False):
    """
    Label image for the surface extraction: cells keep their labels (>= 2),
    the background becomes the ECS (label 1). If the image has a roimask,
    only the background inside the ROI becomes ECS, the rest stays 0
    (outside of the domain).

    inplace: overwrite imggrid's 'data' instead of copying it; the returned
    grid shares that buffer. Saves one copy of the labels (1 B/voxel for
    uint8), for callers that do not need the original labels afterwards.
    """
    data = np.asarray(imggrid.cell_data["data"]) if inplace else np.array(imggrid.cell_data["data"])
    ecs = data == 0
    if "roimask" in imggrid.array_names:
        # in place: roimask.astype(bool) was a third full-size temporary (1 B/voxel)
        np.logical_and(ecs, np.asarray(imggrid["roimask"]), out=ecs)
    data[ecs] = ECS_LABEL
    grid = pv.ImageData(
        dimensions=imggrid.dimensions, spacing=imggrid.spacing, origin=imggrid.origin
    )
    grid.cell_data["data"] = data
    return grid


def extract_surface(imggrid, smoothing_scale=1.2, iterations=None, inplace=False, **kwargs):
    """
    Smoothed, triangulated multi-label surface of the label image (cell data
    'data', 0 = outside), with cell data 'boundary_labels' (n_faces, 2); dx is
    stored in the field data. kwargs go to imagemesh's extract_surface, e.g.
    method="fair" (volume-preserving fairing bounded by the voxel surface, with
    alpha, dead_zone, max_distance, ...) instead of the default Laplacian
    smoothing, whose displacement is limited to smoothing_scale * dx.
    inplace: see prepare_labels (imggrid's labels are overwritten).
    """
    return extract_label_surface(
        prepare_labels(imggrid, inplace=inplace),
        smoothing_scale=smoothing_scale,
        iterations=iterations,
        **kwargs,
    )
