
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

lstr = "label"
# The extracellular space is label 1, not 0. Surface nets (see `use surface
# nets` / the imagemesh migration) emit boundary_labels as pairs: on the two-cell
# pair mesh they are [1,0] for the box exterior, [1,2] and [1,3] for the two
# membranes. So 0 means "outside the meshed volume" and 1 is the ECS; the tet
# mesh carries no label 0 at all.
#
# With ecs_id = 0 this found no ECS, counted the extracellular bulk as a third
# cell, and reported nfacets_membrane 0 - i.e. every mesh built since that
# migration looked membrane-less. The same mesh at ecs_id = 1 gives 438 membrane
# facets, 16107 ECS tets and 733 intracellular.
#
# Meshes built BEFORE the surface-nets migration do use 0 (results/cells_cube_*,
# results/cells/, fix_labeling/test_1 - all have ntets_ecs > 0 under the old
# constant). Re-evaluating those with this file now mislabels them. Accepted
# deliberately: current meshes are the ones that matter.
ecs_id = 1


def compute_local_width(mesh, ecs_id, cell_ids):
    ecs = mesh.extract_cells(np.isin(mesh.cell_data[lstr], ecs_id))
    distances = []
    for cid in cell_ids:
        cell = mesh.extract_cells(np.isin(mesh.cell_data[lstr], [cid]))
        dist = ecs.compute_implicit_distance(cell.extract_surface())
        distances.append(abs(dist.point_data["implicit_distance"]))

    dist = ecs.compute_implicit_distance(mesh.extract_surface())
    distances.append(abs(dist.point_data["implicit_distance"]))

    distances = np.array(distances).T
    distances.sort()
    min_dist = distances[:, 0] + distances[:, 1]
    ecs["local_width"] = min_dist
    ecs = ecs.point_data_to_cell_data()
    ecs = ecs.compute_cell_sizes()
    return ecs.cell_data["local_width"], abs(ecs.cell_data["Volume"])


def plot_local_width(width, volume, filename):
    plt.figure(dpi=300)
    sns.histplot(
        x=width,
        weights=volume,
        bins=40,
        kde=True,
        stat="percent",
        edgecolor="white",
        kde_kws={"bw_adjust": 1},
    )
    plt.xlabel("local width (nm)")
    plt.ylabel("relative frequency (%)")
    plt.tight_layout()
    plt.savefig(filename)

