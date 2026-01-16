from pydrake.all import (
    RigidTransform,
    RotationMatrix,
    MultibodyPlant,
    Context,
    CollisionChecker,
    InverseKinematics,
)
import trimesh
from matplotlib import pyplot as plt
import numpy as np
from defs import GlobalConstants
from motion_planning import solve_IK
from helpers import (
    get_gripper_frame_from_plant,
    plot_n_by_3_mat,
    convert_trimesh_to_drake_mesh,
    ignore_collision_for,
)
from typing import Callable, Tuple, List, Literal
import logging

logger = logging.getLogger(__name__)

# Structure: (point_1, point_2, normal_1, normal_2)
AntipodeCandidateType = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
# Structure: (X_WGactual, AntipodeCandidateType, q_grasp, q_prepick)
AntipodeSelectionType = Tuple[
    RigidTransform, AntipodeCandidateType, np.ndarray, np.ndarray
]


def sample_colinear_points(
    mesh: trimesh.Trimesh, n_sample_points: int, seed: int | None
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
    # sample `n_sample_points` from the surface of the mesh
    # seed again for good measure, I think there's a slight bug that occurs where
    # the seed doesn't fully determine everything because I quit out of the program partway through
    np.random.seed(seed)
    samples, face_indices = trimesh.sample.sample_surface(  # type: ignore
        mesh, n_sample_points, seed=seed
    )

    # index into the mesh `face_normals` to get the normals q for all the sampled points
    normals = mesh.face_normals[face_indices]

    for i in range(n_sample_points):
        # check for the first point hit while traversing a ray starting at the sampled point
        # and moving along the negative of the normal vector
        ray_origin = samples[i:i+1]
        sample_normal = normals[i:i+1]
        ray_direction = -sample_normal

        locations, _, hit_face_indices = mesh.ray.intersects_location(ray_origin, ray_direction)

        # if no hits are found, skip this point
        if len(locations) == 0:
            continue

        # get the `face_normal` from the mesh corresponding to the colinear point.
        first_hit_location = locations[0]
        first_hit_face_normal = mesh.face_normals[hit_face_indices[0]]

        # add the tuple of the two points and their normals to the `candidates` list
        candidates.append((ray_origin, first_hit_location, sample_normal, first_hit_face_normal))
    return candidates


def compute_grasp_from_points(
    antipodal_pt: AntipodeCandidateType,
    x_axis_rotation: float = 0,
) -> RigidTransform | None:
    """
    Given the tuple of antipodal points and their normals on the object O, compute the grasp X_OG.
    :param x_axis_rotation: Rotation of the grasp candidate (in radians) around the x-axis (0 starts the grasp with y-axis pointing downwards)
    """
    z_axis_O = np.array([0.0, 0.0, 1.0])

    sample_loc, other_sample_loc, sample_normal, other_sample_normal = antipodal_pt

    # the x-axis of frame G is given by the normal of the sampled point in frame O
    x_axis_G = sample_normal.ravel()

    # if the x-axis of frame G is parallel to the frame O z-axis, return None
    # TODO: These are mainly just grasps that are doing the top and bottom of a mesh.
    # Might be worth removing this and testing.
    if np.isclose(abs(np.dot(x_axis_G, z_axis_O)), 1, atol=5e-2):
        return None

    # the y-axis of frame G should point along the -z axis of the O, such
    #       that we pick up the object from above.
    #       The x and y axis have to be orthogonal, so project. (Hint: Gram-Schmidt)

    y_axis_G = -z_axis_O

    # Gram-Schmidt process
    proj_y_on_x = (np.dot(y_axis_G, x_axis_G) / np.dot(x_axis_G, x_axis_G)) * x_axis_G
    y_axis_G = y_axis_G - proj_y_on_x # y axis is now orthogonal

    # the z-axis of frame G is orthogonal to the x- and y-axis of frame G
    z_axis_G = np.linalg.cross(x_axis_G, y_axis_G)

    # construct the rotation matrix R_OG
    R_OG = np.zeros((3,3))
    R_OG[:, 0] = x_axis_G
    R_OG[:, 1] = y_axis_G
    R_OG[:, 2] = z_axis_G

    R_OG = RotationMatrix(R_OG)

    # Incorporate the specified x-axis rotation on this gripper
    R_OG = R_OG.multiply(RotationMatrix.MakeXRotation(x_axis_rotation))

    # TODO: Produce a few grasp candidates with random rotations on the (y-axis) so we're always
    # picking it up in an aligned way (alternate b/t cardinal directions)
    # Should be able to solve for pick and pre-pick poses for the configuration.
    # Wonder if I could directly optimize for the best gripper rotation?
    # Check out the class for minimum_distance_lb_constraint: https://drake.mit.edu/pydrake/pydrake.multibody.inverse_kinematics.html#pydrake.multibody.inverse_kinematics.MinimumDistanceLowerBoundConstraint

    # define p_OG_O by computing the median of the two colinear points.
    p_OG_O = np.median(np.vstack((sample_loc, other_sample_loc)), axis=0)

    # define the transform X_OG, then add an offset of -0.1m in the y-axis to account for finger length
    # return the resulting transform
    X_OG = RigidTransform(R_OG, p_OG_O)

    # Offset
    offset = [0, -0.1, 0]
    X_GGoff = RigidTransform(offset)  # type: ignore

    X_OGoff = X_OG @ X_GGoff    
    return X_OGoff


# TODO: Need a better way to do this (multibody plant?)
def check_collision_free(
    X_WG: RigidTransform,
    plant: MultibodyPlant,
    q_initial: np.ndarray,
    plant_context: Context,
    collision_dist=0.001,
    pos_tol=0.0,
    max_iters=50,
    repel_point: np.ndarray | None = None,
    mode: Literal["finger_priority", "gripper_priority"] = "finger_priority",
    ik_modification_function: Callable[[InverseKinematics], None] | None = None,
) -> tuple[bool, np.ndarray | None]:
    """
    Checks if it is possible to form an IK configuration with the gripper pose that doesn't collide with the world.
    params:
        X_WG (ndarray): RigidTransform of the gripper.
    returns:
        True if the gripper is in a collision free pose, False otherwise.
        If true, also returns the solved IK pose.
    """

    # Use our plant to try and solve for IK w/o collisions (using a very restrictive formulation)
    gripper_frame = get_gripper_frame_from_plant(plant)
    ik_result = solve_IK(
        plant,
        plant_context,
        X_WG,
        gripper_frame,
        q_initial,
        collision_dist=collision_dist,
        theta_bound=0.01 * np.pi,
        pos_tol=pos_tol,
        max_iters=max_iters,  # Limit max iters to solve quickly
        verbose=False,
        repel_point=repel_point,
        mode=mode,
        ik_modification_function=ik_modification_function,
    )

    # Check our IK result and see if we could do it.
    if ik_result is not None:
        return True, ik_result
    else:
        return False, None


# TODO: Am I going crazy or are the antipode grasp candidates
# not going towards the middle of the meat can?
# Maybe it’s bad IK? Been trying to debug this and it might be a
#  problem with IK collision but not sure
# (see how everything is bunched on one side when plotting output)
def get_filtered_grasps(
    candidate_list: List[AntipodeCandidateType],
    antipodal_thresh: float,
    max_pt_dist: float,
    min_pt_dist: float,
    X_WO: RigidTransform,
    collision_checker: CollisionChecker,
    q_initial: np.ndarray,
    original_mesh: trimesh.Trimesh,
    plot_output: bool = False,
    log_level=logging.INFO,
) -> List[AntipodeSelectionType]:
    """
    Return a list of grasps filtered on the following criteria
    (1) Antipodality: antipodality is a good heuristic for finding grasps with a large total wrench cone
    (2) Point Distance: pairs of points too far apart won't fit inside the gripper.
        Points too close together are "false positives", that appear due to the numerics of the ray casting.
    (3) Collision:
    """
    log = lambda x: logger.log(log_level, x)
    drake_mesh = convert_trimesh_to_drake_mesh(original_mesh)
    gripper_frame = get_gripper_frame_from_plant(collision_checker.plant())
    gripper_body = gripper_frame.body()

    log(f"Number of Grasp Candidates: {len(candidate_list)}")

    non_antipodal_counter = 0
    distance_condition_counter = 0
    candidate_grasp_counter = 0
    collision_counter = 0
    prepick_collision_counter = 0
    grasp_to_prepick_feasibility_counter = 0

    filtered_candidates = []
    saved_candidates = []  # Extra debug variable
    for candidate in candidate_list:
        # compute the dot product of the normals.
        # If the points are roughly antipodal, their dot product will be less than the antipodal_thresh.
        sample_loc, other_sample_loc, sample_normal, other_sample_normal = candidate
        if not (sample_normal.dot(other_sample_normal) < antipodal_thresh):
            non_antipodal_counter += 1
            continue        

        # compute the distance between the point pairs. check that it is between
        # max_pt_dist and min_pt_dist.
        distance_condition = min_pt_dist <= np.linalg.norm(sample_loc - other_sample_loc) <= max_pt_dist
        if not distance_condition:
            distance_condition_counter += 1
            continue

        # To facilitate grasps that are not just "top down", try a few rotations around the x-axis (left and right side)
        # The priority is to grab an object from the top before anything else.
        # Note that we never try and grasp an object from the bottom.
        # TODO: Could also be done with a while loop and randomly generated x rotations, but
        # this is a simpler solution for now.
        # TODO: Make more efficient? Takes around 2.8 seconds for 500 iters of the main function.
        x_rot_candidates = [0, np.pi / 2, -np.pi / 2]
        for x_rotation in x_rot_candidates:
            # Clean up collision checker to remove our added shape and collision filter.
            cleanup_collision_checker(collision_checker)
            # compute the grasp corresponding to the candidate list
            # if the grasp computation fails (returns None), then `continue` to the next candidate
            candidate_grasp = compute_grasp_from_points(
                candidate, x_axis_rotation=x_rotation
            )
            if candidate_grasp is None:
                candidate_grasp_counter += 1
                continue

            # map the grasp to the world frame and check if it is collision free.
            X_WG = X_WO @ candidate_grasp
            collision_free_status, grasp_ik_result = check_collision_free(
                X_WG,
                collision_checker.plant(),
                q_initial,
                collision_checker.plant_context(),
                mode="finger_priority",
                pos_tol=GlobalConstants().grasp_ik_pos_tol,
            )
            if not collision_free_status:
                collision_counter += 1
                continue

            # Also check if the grasp has a collision-free prepick pose (should be easy).
            assert grasp_ik_result is not None

            # Get the actual solved for X_WG after IK adjustments
            collision_checker.plant().SetPositions(
                collision_checker.plant_context(), grasp_ik_result
            )
            X_WGactual = gripper_frame.CalcPoseInWorld(
                collision_checker.plant_context()
            )
            collision_checker.plant().SetPositions(
                collision_checker.plant_context(), q_initial
            )  # Reset positions

            # Add our convex hull to our gripper such that it maintains its current world position
            # at the gripper's solved grasp pose, and is still parented to it. Math reasoning is shown below:
            # X_WG @ X_GO = X_WO <-- X_GO is what we set, X_WG changes.
            # X_WO is given
            # X_GO = X_GW @ X_WO

            # X_WO @ X_OG = X_WG
            # X_OW @ X_WO @ X_OG = X_OW @ X_WG
            # X_OG = X_OW @ X_WG
            # X_GO = (X_OW @ X_WG)^(-1)

            X_GO = X_WGactual.InvertAndCompose(X_WO)
            collision_checker.AddCollisionShapeToBody(
                "custom_shapes",
                gripper_body,
                drake_mesh,
                X_GO,
            )

            # We've now picked our object up, so we can now ignore the collision b/t the convex hull and original mesh
            ignore_collision_for(
                grasp_ik_result, collision_checker, model_name="gripper"
            )
            assert collision_checker.CheckConfigCollisionFree(grasp_ik_result)

            # Now solve for our pre-pick pose with our updated collision checker so that it remains collision-free.

            # TODO: Better way to check prepick collision status? Might be nice to use a
            # CollisionChecker and its CalcRobotClearance() method with some smart things added to it
            # Could take an existing basic one and use AddCollisionShapeToBody() with the object and add its collision status as constraint

            # When making grasps try and get the gripper body away from the mesh centroid.
            # This is done to try and make prepicks more reasonable as possible (i.e. don't want a prepick pulling an object in a weird direction)
            p_OCentroid = original_mesh.center_mass
            p_WCentroid = X_WO @ p_OCentroid
            prepick_collision_free_status, prepick_ik_result = check_collision_free(
                compute_prepick_pose(X_WGactual),
                collision_checker.plant(),
                grasp_ik_result,
                collision_checker.plant_context(),
                max_iters=GlobalConstants().grasp_prepick_iters,
                collision_dist=GlobalConstants().grasp_prepick_ik_collision_dist,
                repel_point=p_WCentroid,
                pos_tol=GlobalConstants().grasp_prepick_ik_pos_tol,
                mode="finger_priority",
            )

            # TODO: Adjust gripper code to account for offsets in finger location based on x-axis rotation
            if not prepick_collision_free_status:
                prepick_collision_counter += 1
                continue

            assert prepick_ik_result is not None
            if not collision_checker.CheckEdgeCollisionFree(
                grasp_ik_result, prepick_ik_result
            ):
                grasp_to_prepick_feasibility_counter += 1
                continue

            if plot_output:
                saved_candidates.append(candidate)

            # Successful grasp.
            filtered_candidates.append(
                [X_WGactual, candidate, grasp_ik_result, prepick_ik_result]
            )
            break  # don't add multiple x_rotations of the same grasp location

    if plot_output:
        # Plot all our saved candidates w/ lines between them.
        candidate_pts_1 = np.vstack([candidate[0] for candidate in saved_candidates])
        candidate_pts_2 = np.vstack([candidate[1] for candidate in saved_candidates])
        plot_n_by_3_mat(candidate_pts_1, num=1, label="Sampled Points")
        plot_n_by_3_mat(candidate_pts_2, newfig=False, label="Sampled Point Opposites")

        # Get the current 3D Axis
        ax = plt.gca()
        for candidate in saved_candidates:
            # Plot lines between candidate points
            pt_1 = candidate[0].ravel()
            pt_2 = candidate[1].ravel()
            ax.plot(
                [pt_1[0], pt_2[0]],
                [pt_1[1], pt_2[1]],
                [pt_1[2], pt_2[2]],
                color="b",
                alpha=0.4,
            )

    log(f"{distance_condition_counter = }")
    log(f"{non_antipodal_counter = }")
    log(f"{candidate_grasp_counter = }")
    log(f"{collision_counter = }")
    log(f"{prepick_collision_counter = }")
    log(f"{grasp_to_prepick_feasibility_counter = }")
    log(f"Found {len(filtered_candidates)} possible grasps.")

    # Clean up our collision checker before returning.
    cleanup_collision_checker(collision_checker)

    return filtered_candidates


def cleanup_collision_checker(collision_checker):
    collision_checker.RemoveAllAddedCollisionShapes()
    collision_checker.SetCollisionFilterMatrix(
        collision_checker.GetNominalFilteredCollisionMatrix()
    )


def sample_grasp(
    mesh: trimesh.Trimesh,
    X_WO: RigidTransform,
    q_initial: np.ndarray,
    collision_checker: CollisionChecker,
    n_sample_pts: int = 500,
    seed: int | None = None,
    plot_output: bool = False,
) -> AntipodeSelectionType:
    """
    Sample a single antipodal grasp from a mesh object.

    :param mesh: Mesh to sample. a grasp on.
    :type mesh: trimesh.Trimesh
    :param X_WO: Object transform in the world (if mesh in local coordinates).
    :type X_WO: RigidTransform
    :param plant: Plant used for collision checking.
    :type plant: MultibodyPlant
    :param q_initial: Current / Initial joint configuration of robot.
    :type q_initial: np.ndarray
    :param plant_context: Plant Context
    :type plant_context: Context
    :param n_sample_pts: Number of points to sample on mesh. Increases runtime.
    :type n_sample_pts: int
    :param seed: Integer seed for grasp sampling.
    :type seed: int or None
    :return: X_WG, the world to grasp RigidTransform.
    :rtype: RigidTransform
    """
    colinear_pts = sample_colinear_points(mesh, n_sample_points=n_sample_pts, seed=seed)
    candidate_grasps = get_filtered_grasps(
        colinear_pts,
        antipodal_thresh=-0.95,
        max_pt_dist=0.08,
        min_pt_dist=0.005,
        X_WO=X_WO,
        collision_checker=collision_checker,
        q_initial=q_initial,
        original_mesh=mesh,
        plot_output=plot_output,
    )

    # Sort grasps by how close they are to our object's center of mass.
    def _grasp_centrality_key(grasp_selection: AntipodeSelectionType) -> float:
        # Compute grasp position
        _, candidate_points, _, _ = grasp_selection
        grasp_centroid = (candidate_points[0] + candidate_points[1]) / 2.0

        # ...and compare it to mesh center of mass
        return float(np.linalg.norm(mesh.center_mass - grasp_centroid))

    # Return grasp that closest to the center of the mesh
    sorted_grasps = sorted(candidate_grasps, key=_grasp_centrality_key)

    if plot_output:
        # Display the best grasp and mesh center of mass
        best_grasp_candidate = sorted_grasps[0][1]
        plot_n_by_3_mat(
            np.vstack([mesh.center_mass]),
            newfig=False,
            marker="*",
            s=40,
            label="Mesh C.O.M.",
        )
        plot_n_by_3_mat(
            np.vstack([best_grasp_candidate[0], best_grasp_candidate[1]]),
            newfig=False,
            marker="X",
            s=80,
            label="Selected Grasp Candidate",
        )
        plt.title("Sampled Grasp Candidates")
        plt.legend()

    return sorted_grasps[0]


def compute_prepick_pose(X_WG: RigidTransform) -> RigidTransform:
    X_GGprepick = RigidTransform([0, -GlobalConstants().grasp_prepick_dist, 0.0])  # type: ignore
    return X_WG @ X_GGprepick
