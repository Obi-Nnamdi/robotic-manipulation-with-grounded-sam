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