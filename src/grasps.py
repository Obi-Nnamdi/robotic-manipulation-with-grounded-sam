from pydrake.all import (
    RigidTransform,
    RotationMatrix,
)
import trimesh
import numpy as np
from typing import Tuple, List

# Structure: (point_1, point_2, normal_1, normal_2)
AntipodeCandidateType = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def sample_colinear_points(
    mesh: trimesh.Trimesh, n_sample_points: int
) -> List[AntipodeCandidateType]:
    """
    Compute n_sample_points point pairs for the mesh that are colinear.
    This is done by sampling points from the surface and casting a ray along the normal vector of that point
    until another point on the mesh surface is hit. This function returns
    a list of length n_sample_points of tuples, with every tuple having the structure:
    (point_1, point_2, normal_1, normal_2)

    Note that the returned points will be expressed in the object frame.
    """
    candidates = []

    # TODO: sample `n_sample_points` from the surface of the mesh
    samples, face_indices = trimesh.sample.sample_surface(mesh, n_sample_points)

    # TODO: index into the mesh `face_normals` to get the normals q for all the sampled points
    normals = mesh.face_normals[face_indices]

    for i in range(n_sample_points):
        # TODO: check for the first point hit while traversing a ray starting at the sampled point
        # and moving along the negative of the normal vector
        ray_origin = samples[i:i+1]
        sample_normal = normals[i:i+1]
        ray_direction = -sample_normal

        locations, _, hit_face_indices = mesh.ray.intersects_location(ray_origin, ray_direction)

        # TODO: if no hits are found, skip this point
        if len(locations) == 0:
            continue

        # TODO: get the `face_normal` from the mesh corresponding to the colinear point.
        first_hit_location = locations[0]
        first_hit_face_normal = mesh.face_normals[hit_face_indices[0]]

        # TODO: add the tuple of the two points and their normals to the `candidates` list
        candidates.append((ray_origin, first_hit_location, sample_normal, first_hit_face_normal))
    return candidates

def compute_grasp_from_points(
    antipodal_pt: AntipodeCandidateType,
) -> RigidTransform | None:
    """
    Given the tuple of antipodal points and their normals on the object O, compute the grasp X_OG.
    """
    z_axis_O = np.array([0.0, 0.0, 1.0])

    sample_loc, other_sample_loc, sample_normal, other_sample_normal = antipodal_pt

    # TODO: the x-axis of frame G is given by the normal of the sampled point in frame O
    x_axis_G = sample_normal.ravel()

    # TODO: if the x-axis of frame G is parallel to the frame O z-axis, return None
    if (abs(np.dot(x_axis_G, z_axis_O)) == 1):
        return None

    # TODO: the y-axis of frame G should point along the -z axis of the O, such
    #       that we pick up the object from above.
    #       The x and y axis have to be orthogonal, so project. (Hint: Gram-Schmidt)

    y_axis_G = -z_axis_O

    # Gram-Schmidt process
    proj_y_on_x = (np.dot(y_axis_G, x_axis_G) / np.dot(x_axis_G, x_axis_G)) * x_axis_G
    y_axis_G = y_axis_G - proj_y_on_x # y axis is now orthogonal

    # TODO: the z-axis of frame G is orthogonal to the x- and y-axis of frame G
    z_axis_G = np.linalg.cross(x_axis_G, y_axis_G)

    # TODO: construct the rotation matrix R_OG
    R_OG = np.zeros((3,3))
    R_OG[:, 0] = x_axis_G
    R_OG[:, 1] = y_axis_G
    R_OG[:, 2] = z_axis_G

    # Newly-added: Fixing "squashed" rotation matrices that result for some reason (bad determinant)
    if np.linalg.det(R_OG) < 0.99 or np.linalg.det(R_OG) > 1.01:
        return None

    R_OG = RotationMatrix(R_OG)

    # TODO: define p_OG_O by computing the median of the two colinear points.
    p_OG_O = np.median(np.vstack((sample_loc, other_sample_loc)), axis=0)

    # TODO: define the transform X_OG, then add an offset of -0.1m in the y-axis to account for finger length
    # return the resulting transform
    X_OG = RigidTransform(R_OG, p_OG_O)

    # TODO: Produce a few grasp candidates with random rotations on the (y-axis) so we're always
    # picking it up in an aligned way (alternate b/t cardinal directions)
    # Should be able to solve for pick and pre-pick poses for the configuration.
    # Wonder if I could directly optimize for the best gripper rotation?
    # Check out the class for minimum_distance_lb_constraint: https://drake.mit.edu/pydrake/pydrake.multibody.inverse_kinematics.html#pydrake.multibody.inverse_kinematics.MinimumDistanceLowerBoundConstraint

    # Offset
    offset = [0, -0.1, 0]
    X_GGoff = RigidTransform(offset)

    X_OGoff = X_OG @ X_GGoff    
    return X_OGoff

# TODO: Need a better way to do this (multibody plant?)
def check_collision_free(X_WG: RigidTransform) -> bool:
    """
    Checks if the gripper collides with the table. The table can be represented as a flat plane centered at the
    origin with a normal vector pointing in the z-axis in world coordinates.
    params:
        X_WG (ndarray): (4x4) matrix describing gripper frame in the world coordinates
    returns:
        True if the gripper is in a collision free pose, False otherwise
    """
    gripper_vertices = np.array([[-0.073, -0.085383, -0.025], [0.073, 0.069, 0.025]])
    # vertices modeling the gripper collision body in homogenous coordinates (N x 4)
    verts_h = np.hstack((gripper_vertices, np.ones((gripper_vertices.shape[0], 1))))

    # TODO: map the gripper vertices to the world frame
    world_frame_coords = X_WG.GetAsMatrix4() @ verts_h.T # (4 x 4) x (4 x N) -> 4 x N
    # world_frame_coords = X_WG.multiply(gripper_vertices.T)


    # TODO: the gripper is collision free if all the vertices are above z=0.
    # return true if collision free, false otherwise
    return bool(np.all(world_frame_coords[2, :] > 0))

def get_filtered_grasps(
    candidate_list: List[AntipodeCandidateType],
    antipodal_thresh: float,
    z_axis_thresh: float,
    max_pt_dist: float,
    min_pt_dist: float,
    X_WO: RigidTransform,
) -> List[RigidTransform]:
    """
    Return a list of grasps filtered on the following criteria
    (1) Antipodality: antipodality is a good heuristic for finding grasps with a large total wrench cone
    (2) Point Distance: pairs of points too far apart won't fit inside the gripper.
        Points too close together are "false positives", that appear due to the numerics of the ray casting.
    (3) Collision:
    """
    print(f"{len(candidate_list) = }")
    non_antipodal_counter = 0
    distance_condition_counter = 0
    candidate_grasp_counter = 0
    collision_counter = 0
    filtered_candidates = []
    for candidate in candidate_list:
        # TODO: compute the dot product of the normals.
        # If the points are roughly antipodal, their dot product will be less than the antipodal_thresh.
        sample_loc, other_sample_loc, sample_normal, other_sample_normal = candidate
        if not (sample_normal.dot(other_sample_normal) < antipodal_thresh):
            non_antipodal_counter += 1
            continue        

        # TODO: compute the distance between the point pairs. check that it is between
        # max_pt_dist and min_pt_dist.
        distance_condition = min_pt_dist <= np.linalg.norm(sample_loc - other_sample_loc) <= max_pt_dist
        if not distance_condition:
            distance_condition_counter += 1
            continue

        # TODO: compute the grasp corresponding to the candidate list
        # if the grasp computation fails (returns None), then `continue` to the next candidate
        candidate_grasp = compute_grasp_from_points(candidate)
        if candidate_grasp is None:
            candidate_grasp_counter += 1
            continue

        # TODO: map the grasp to the world frame and check if it is collision free.
        # TODO: Actually do this
        X_WG = X_WO @ candidate_grasp
        if not check_collision_free(X_WG):
            collision_counter += 1
            continue

        # TODO: If a candidate passes all three checks, add the grasp in world-frame to `filtered_candidates`
        filtered_candidates.append(X_WG)

    print(f"{distance_condition_counter = }")
    print(f"{non_antipodal_counter = }")
    print(f"{candidate_grasp_counter = }")
    print(f"{collision_counter = }")
    return filtered_candidates

def sample_grasp(
    mesh: trimesh.Trimesh, X_WO: RigidTransform, n_sample_pts: int = 500
) -> RigidTransform:
    colinear_pts = sample_colinear_points(mesh, n_sample_points=n_sample_pts)
    candidate_grasps = get_filtered_grasps(
        colinear_pts,
        antipodal_thresh=-0.95,
        z_axis_thresh=0.8,
        max_pt_dist=0.08,
        min_pt_dist=0.005,
        X_WO=X_WO,
    )
    return candidate_grasps[0]

def compute_prepick_pose(X_WG: RigidTransform) -> RigidTransform:
    X_GGprepick = RigidTransform([0, -0.17, 0.0])
    return X_WG @ X_GGprepick
