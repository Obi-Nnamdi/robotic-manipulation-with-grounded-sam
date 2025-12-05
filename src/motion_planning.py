from typing import List

import time
import numpy as np
import pydot
from IPython.display import SVG, display
from pydrake.all import (
    AddDefaultVisualization,
    AddMultibodyPlantSceneGraph,
    CompositeTrajectory,
    Context,
    Diagram,
    DiagramBuilder,
    GraphOfConvexSets,
    GraphOfConvexSetsOptions,
    HPolyhedron,
    InverseKinematics,
    IrisInConfigurationSpace,
    IrisOptions,
    Meshcat,
    LoadIrisRegionsYamlFile,
    MathematicalProgram,
    MultibodyPlant,
    RotationMatrix,
    Parser,
    Point,
    Rgba,
    RigidBodyFrame,
    RigidTransform,
    SaveIrisRegionsYamlFile,
    Solve,
    Sphere,
    StartMeshcat,
)
from pydrake.planning import GcsTrajectoryOptimization


# Using GCS.
def solve_IK(
    plant: MultibodyPlant,
    plant_context: Context,
    X_WG_target: RigidTransform,
    ee_frame: RigidBodyFrame,
    q_initial: np.ndarray,
    theta_bound: float = 0.01 * np.pi,
) -> np.ndarray | None:
    """
    Version of IK for GCS.
    """

    ik = InverseKinematics(plant, plant_context)
    # TODO: add a minimum distance we must keep from all geometries in our environment
    # (this is to prevent collisions)
    # use a minimum distance (aka bound in the Drake function args) of 0.001
    # and an influence_distance_offset of 0.01
    ik.AddMinimumDistanceLowerBoundConstraint(0.001, influence_distance_offset=0.01)

    goal_pos = X_WG_target.translation()
    # Constrain our end effector (the gripper) to be at the goal position
    ik.AddPositionConstraint(
        ee_frame, [0, 0, 0], plant.world_frame(), goal_pos, goal_pos
    )

    # Constrain rotation
    ik.AddOrientationConstraint(
        ee_frame,
        RotationMatrix(),
        plant.world_frame(),
        X_WG_target.rotation(),
        theta_bound,
    )

    #  TODO: get the joint space variables
    q_vars = ik.q()[:7]

    # TODO: get the program from your Inverse Kinematics object
    prog = ik.prog()

    # TODO: add a distance squared cost on the difference
    # between your initial joint locations and your joint variables
    # Hint: use AddQuadraticErrorCost
    prog.AddQuadraticErrorCost(1.0, q_initial, q_vars)

    # TODO: set an initial guess for your IK solve to your initial position
    prog.SetInitialGuess(q_vars, q_initial)

    # TODO: solve your IK program
    result = Solve(prog)
    if not result.is_success():
        raise RuntimeError("IK did not succeed")

    return result.GetSolution(q_vars)


def solve_ik_for_pose(
    plant: MultibodyPlant,
    X_WG_target: RigidTransform,
    q_nominal: tuple = tuple(
        np.array([0.0, 0.1, 0.0, -1.2, 0.0, 1.6, 0.0])  # the inital joint poisitions
    ),
    theta_bound: float = 0.01 * np.pi,
    pos_tol: float = 0.015,
) -> tuple:
    """
    Solve IK for a single end-effector pose.

    Args:
        plant: A MultibodyPlant with the iiwa + gripper model.
        X_WG_target: Desired gripper pose in world frame.
        q_nominal: Nominal joint angles for joint-centering.
        theta_bound: Orientation tolerance (radians).
        pos_tol: Position tolerance (meters).

    Returns:
        q_solution: 7 element tuple representing the Optimal
        joint configuration. Each element of the tuple is a float.
    """
    world_frame = plant.world_frame()
    gripper_frame = plant.GetFrameByName("body")

    ik = InverseKinematics(plant)
    q_vars = ik.q()[:7]
    prog = ik.prog()

    # TODO: Add Orientation constraint
    ik.AddOrientationConstraint(gripper_frame, RotationMatrix(), world_frame, X_WG_target.rotation(), theta_bound)

    # TODO: Add Position constraint
    ik.AddPositionConstraint(gripper_frame, [0, 0, 0], world_frame, X_WG_target.translation() - pos_tol, X_WG_target.translation() + pos_tol)

    # TODO: Add Joint centering cost
    prog.AddQuadraticErrorCost(1.0, q_nominal, q_vars)

    # Initial guess
    prog.SetInitialGuess(q_vars, q_nominal)

    result = Solve(prog)
    if not result.is_success():
        raise RuntimeError("IK did not succeed")

    return tuple(result.GetSolution(q_vars))


def AnimateIris(
    root_diagram: Diagram,
    root_context: Context,
    plant: MultibodyPlant,
    region: HPolyhedron,
    speed: float,
    meshcat: Meshcat,
    running_as_notebook: bool = True,
) -> None:
    """
    A simple hit-and-run-style idea for visualizing the IRIS regions:
    1. Start at the center. Pick a random direction and run to the boundary.
    2. Pick a new random direction; project it onto the current boundary, and run along
       it. Repeat
    """

    plant_context = plant.GetMyContextFromRoot(root_context)

    q = region.ChebyshevCenter()
    plant.SetPositions(plant_context, q)
    root_diagram.ForcedPublish(root_context)

    print("Press the 'Stop Animation' button in Meshcat to continue.")
    meshcat.AddButton("Stop Animation", "Escape")

    rng = np.random.default_rng()
    nq = plant.num_positions()
    prog = MathematicalProgram()
    qvar = prog.NewContinuousVariables(nq, "q")
    prog.AddLinearConstraint(region.A(), 0 * region.b() - np.inf, region.b(), qvar)
    cost = prog.AddLinearCost(np.ones((nq, 1)), qvar)

    while meshcat.GetButtonClicks("Stop Animation") < 1:
        direction = rng.standard_normal(nq)
        cost.evaluator().UpdateCoefficients(direction)

        result = Solve(prog)
        assert result.is_success()

        q_next = result.GetSolution(qvar)

        # Animate between q and q_next (at speed):
        # TODO: normalize step size to speed... e.g. something like
        # 20 * np.linalg.norm(q_next - q) / speed
        for t in np.append(np.arange(0, 1, 0.05), 1):
            qs = t * q_next + (1 - t) * q
            plant.SetPositions(plant_context, qs)
            root_diagram.ForcedPublish(root_context)
            if running_as_notebook:
                time.sleep(0.05)

        q = q_next

        if not running_as_notebook:
            break

    meshcat.DeleteButton("Stop Animation")


def show_gcs_graph(graph_of_convex_sets: GraphOfConvexSets) -> None:
    display(
        SVG(
            pydot.graph_from_dot_data(graph_of_convex_sets.GetGraphvizString())[
                0
            ].create_svg()
        )
    )
