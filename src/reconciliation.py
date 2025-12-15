from pydrake.all import (
    DiagramBuilder,
    Simulator,
    StartMeshcat,
    RobotDiagram,
    Diagram,
    PointCloud,
    RgbdSensor,
    RigidTransform,
    ImageRgba8U,
    CameraInfo,
    ImageDepth32F,
    Context,
    MultibodyPlant,
    Meshcat,
    Parser,
    QuaternionFloatingJoint,
    PrismaticJoint,
    ModelInstanceIndex,
    WeldJoint,
    RotationMatrix,
    Frame,
    RigidBody,
)

from manipulation.station import (
    LoadScenario,
    MakeHardwareStation,
    AddPointClouds,
    AppendDirectives,
)

from scipy.spatial import KDTree
from scipy.sparse import csgraph

from helpers import convert_drake_pc_to_trimesh_pc, convert_trimesh_pc_to_drake_pc

from manipulation.create_sdf_from_mesh import create_sdf_from_mesh

from pathlib import Path

from manipulation.scenarios import AddWsg

import numpy as np
import trimesh

# TODO: Use Open3D? Use Scipy?
def prune_outliers_from_pc_with_trimesh(pc: PointCloud, radius:float = 0.01) -> PointCloud:
    """
    Prune outliers from a Drake PointCloud.
    
    :param pc: Point Cloud to prune outliers from.
    :type pc: PointCloud
    :param radius: Points farther than this distance away from other points are culled.
    :type radius: 0.01
    """
    trimesh_pc = convert_drake_pc_to_trimesh_pc(pc)

    # Ask trimesh to give us all points that are farther away than `radius` from their peers.
    culled, mask = trimesh.points.remove_close(trimesh_pc.vertices, radius)

    # Invert that mask to get the point's we're keeping
    trimesh_pc.vertices = trimesh_pc.vertices[~mask]
    return convert_trimesh_pc_to_drake_pc(trimesh_pc)

def prune_outliers_from_pc_with_KDTree(pc: PointCloud, radius:float = 0.01, min_neighbors = 2) -> PointCloud:
    """
    Prune outliers from a Drake PointCloud using a scipy cKDTree.
    
    :param pc: Point Cloud to prune outliers from.
    :type pc: PointCloud
    :param radius: Searches for nearest points within this radius.
    :type radius: 0.01
    :param min_neighbors: If there are less than these many points (other than itself) close to a point within radius, it is deleted.
    """

    trimesh_pc = convert_drake_pc_to_trimesh_pc(pc)
    pc_kdtree:KDTree = trimesh_pc.kdtree # technically a cKDTree but doesn't matter.

    # Ask KDTree to find neighbors in our radius in itself (output ordered by the same indices)
    query_results:list[list[int]] = pc_kdtree.query_ball_tree(pc_kdtree, radius)

    # Build a mask list of points we're keeping (have more than the minimum neighbors with itself included)
    min_neighbors_w_self_included = min_neighbors + 1 # Each point will always be a neighbor to itself
    keep_mask = [len(neighbors) >= min_neighbors_w_self_included for neighbors in query_results]

    trimesh_pc.vertices = trimesh_pc.vertices[keep_mask]

    return convert_trimesh_pc_to_drake_pc(trimesh_pc)


# BASIC PSEUDOCODE for reconciliation:
# https://docs.scipy.org/doc/scipy/reference/sparse.csgraph.html#module-scipy.sparse.csgraph
# Try and find largest (strongly connected) component on graph of point clouds (edges could be weighted by number of overlaps to break ties)?
def can_connect_KDTrees(
    first: KDTree, second: KDTree, radius: float = 0.01, overlap_thresh=0.2
) -> tuple[bool, int]:
    """
    Method that tests connection between two KDTrees. Symmetric measure.

    :param first: First KDTree
    :type first: KDTree
    :param second: Second KDTree
    :type second: KDTree
    :param radius: Searches for nearest points within this radius.
    :param overlap_thresh: Proportion of nearest neighbors (divided by `min(first.n, second.n)`) that must be found to consititute a successful connection.
    :return: Description
    :rtype: tuple[bool, int]
    """
    # No empty KD Trees
    assert second.n != 0
    assert first.n != 0

    num_neighbors: int = first.count_neighbors(second, radius)
    # Not really the proportion of second nodes that are connected to the
    # first one since it's non-unique but it's good enough.
    proportion_connected = num_neighbors / min(second.n, first.n)
    return (proportion_connected >= overlap_thresh), num_neighbors


# TODO: Could have GroundedSAM identify a whole bunch of objects and make something similar to this just looking for the top-k connected components.
# (only really makes sense if they're all masks of the same type ig..., but could pick up 5 books or sumn idk)
def reconcile_point_clouds(
    pcs: list[PointCloud],
    radius: float = 0.01,
    overlap_thresh: float = 0.2,
    verbose=False,
) -> tuple[list[PointCloud], list[int]]:
    """
    Reconcile Point Clouds from a single GroundedSAM2 query to find the group of points most likely to belong to the target object.
    Formulates problem as a largest connected component problem on a graph of point clouds, where connections are made between them
    through nearest neighbors. Ties are broken through finding the component with the most points belonging to it.

    :param pcs: List of Drake PointClouds.
    :type pcs: list[PointCloud]
    :param radius: Radius to search for nearest neighbors between point clouds for.
    :type radius: float
    :param overlap_thresh: Higher values set a stricter requirement for what constitutes a "connection" between point clouds.
    :type overlap_thresh: float
    :return: list of the reconciled point cloud group, and a list of indices into the original list of what they were.
    :rtype: tuple[list[PointCloud], list[int]]
    """
    # NOTE: Default overlap_thresh is a bit low maybe?
    # Got a result of 4.86 for two sides of the meat can

    # Convert b/t representations to get KDTrees
    trimesh_pcs = [convert_drake_pc_to_trimesh_pc(drake_pc) for drake_pc in pcs]
    kd_trees = [trimesh_pc.kdtree for trimesh_pc in trimesh_pcs]
    pc_sizes = np.array(
        [tree.n for tree in kd_trees]
    )  # Purely convienience when evaluating connected components.

    # Fill out initial adjacency matrix for graph problems:
    adj_matrix = np.eye(len(pcs))
    for i in range(len(pcs)):
        # Symmetric graph and each node is connected to itself
        for j in range(i + 1, len(pcs)):
            # Ask if we can make a connection
            can_connect, num_neighbors = can_connect_KDTrees(
                kd_trees[i], kd_trees[j], radius, overlap_thresh
            )

            # Symmetrically fill matrix out if so
            if can_connect:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1

    n_components, labels = csgraph.connected_components(
        adj_matrix, directed=False, return_labels=True
    )
    if verbose:
        print(f"{labels = }")

    # Looks like an array of [0, 0, 1, 1, 0, 0, 2, 2, ...] saying what connected component
    # each node belongs to. Use np.unique to work with this data in a nicer way.

    cc_indices, cc_counts = np.unique(labels, return_counts=True)
    max_size_cc = np.max(cc_counts)

    # Find all the connected components that have the highest amount of neighbors
    top_ccs = cc_indices[cc_counts == max_size_cc]

    # Keep records of "scores" for connected components
    cc_scores = []
    for cc_id in top_ccs:
        nodes_in_cc_mask = labels == cc_id
        cc_score = np.sum(pc_sizes[nodes_in_cc_mask])
        cc_scores.append(cc_score)
        if verbose:
            print(f"{cc_id = }")
            print(f"{cc_score = }")

    # Find best connected component
    best_cc_idx = np.argmax(cc_scores)
    best_cc = top_ccs[best_cc_idx]

    if verbose:
        print(f"{best_cc = }")

    # Get all the point clouds belonging to that cc
    clouds_in_best_cc_mask = labels == best_cc

    pc_indices = np.arange(len(pcs))
    reconciled_pc_indices = pc_indices[clouds_in_best_cc_mask].tolist()
    reconciled_pc_group = [pcs[index] for index in reconciled_pc_indices]

    return reconciled_pc_group, reconciled_pc_indices
