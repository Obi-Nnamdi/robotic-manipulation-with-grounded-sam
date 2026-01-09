from typing import List, Literal, Tuple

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
    IrisNp,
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
    BezierCurve,
    SolverOptions,
    SnoptSolverDetails,
    SnoptSolver,
    CommonSolverOption,
    Trajectory,
    RobotDiagram,
    PiecewisePolynomial,
    GcsTrajectoryOptimization,
    TrajectorySource,
    Simulator,
    CommonSampledIrisOptions,
    SceneGraphCollisionChecker,
    Hyperellipsoid,
    IrisNp2Options,
    JointLimits,
    IrisZoOptions,
    IrisNp2,
    IrisZo,
    CollisionCheckerParams,
    ModelInstanceIndex,
)

from manipulation.meshcat_utils import AddMeshcatTriad, PublishPositionTrajectory
from manipulation import running_as_notebook
from helpers import (
    calc_ellipsoid_volume,
    create_living_room_scene,
    get_gripper_frame_from_plant,
    get_iiwa_model_instance_index,
)

from pydrake.planning import GcsTrajectoryOptimization

import logging

from defs import SceneInfo

logger = logging.getLogger(__name__)


# Using GCS.
def solve_IK(
    plant: MultibodyPlant,
    plant_context: Context,
    X_WG_target: RigidTransform,
    ee_frame: RigidBodyFrame,
    q_initial: np.ndarray,
    theta_bound: float = 0.01 * np.pi,
    pos_tol: float = 0,
    raise_error: bool = False,
    max_iters: int | None = None,
    verbose: bool = False,
    mode: Literal["finger_priority", "gripper_priority"] = "finger_priority",
) -> np.ndarray | None:
    """
    Version of IK for GCS.

    :param max_iters: Maximum iterations for built-in SNOPT solver that handles IK problems.
    Reference to documentation found here (section 7.7, "Iterations Limit"): https://web.stanford.edu/group/SOL/guides/sndoc7.pdf#page=74.50.
    A value of 100 seems to be fast but still solve "easy" IK problems. No iteration limit is specified if not present.

    :param mode: Set the mode of the IK solve:
        `finger_priority`: prioritize keeping the finger location in its original location while allowing the gripper body to move and rotate on the x-axis.
        `gripper_priority`: Keep the gripper's specified position and orientation as much as possible (more restrictive).
    """

    ik = InverseKinematics(plant, plant_context)  # type: ignore
    # Add a minimum distance we must keep from all geometries in our environment
    # (this is to prevent collisions)
    # use a minimum distance (aka bound in the Drake function args) of 0.001
    # and an influence_distance_offset of 0.01
    ik.AddMinimumDistanceLowerBoundConstraint(0.001, influence_distance_offset=0.01)

    if mode == "finger_priority":
        # Constrain x axis rotation, leaving other axes free to rotate in a plane:
        xaxis_WG = X_WG_target.rotation().matrix()[:, 0]
        ik.AddAngleBetweenVectorsConstraint(
            ee_frame, [1, 0, 0], plant.world_frame(), xaxis_WG, 0, theta_bound  # type: ignore
        )

        # Add an orientation cost to the other axes
        ik.AddOrientationCost(
            ee_frame, RotationMatrix(), plant.world_frame(), X_WG_target.rotation(), 1.0
        )

        # At the same time, constrain the finger location to be as close to the specified one
        p_gripper_finger = [0, 0.1, 0]  # hardcoded from `compute_grasp_from_points`
        X_GFinger = RigidTransform(p_gripper_finger)
        X_WFinger: RigidTransform = X_WG_target @ X_GFinger
        assert isinstance(X_WFinger, RigidTransform)

        ik.AddPositionConstraint(
            ee_frame,
            p_gripper_finger,
            plant.world_frame(),
            X_WFinger.translation() - pos_tol,
            X_WFinger.translation() + pos_tol,
        )
    elif mode == "gripper_priority":
        # Want the gripper to be as close to its specified position as possible:
        goal_pos = X_WG_target.translation()
        # Constrain our end effector (the gripper) to be at the goal position
        ik.AddPositionConstraint(
            ee_frame, [0, 0, 0], plant.world_frame(), goal_pos - pos_tol, goal_pos + pos_tol  # type: ignore
        )

        # Constrain rotation
        ik.AddOrientationConstraint(
            ee_frame,
            RotationMatrix(),
            plant.world_frame(),
            X_WG_target.rotation(),
            theta_bound,
        )

    # get the joint space variables
    q_vars = ik.q()[:7]

    # get the program from your Inverse Kinematics object
    prog = ik.prog()

    # add a distance squared cost on the difference
    # between your initial joint locations and your joint variables
    # Hint: use AddQuadraticErrorCost
    prog.AddQuadraticErrorCost(1.0, q_initial, q_vars)

    # set an initial guess for your IK solve to your initial position
    prog.SetInitialGuess(q_vars, q_initial)

    # solve your IK program
    solve_options = SolverOptions()
    if max_iters is not None:
        solve_options.SetOption(SnoptSolver.id(), "Iterations", max_iters)

    result = Solve(prog, solver_options=solve_options)
    if verbose:
        print(f"Solver Name: {result.get_solver_id().name()}")

        # Assuming SNOPT Solver Details
        solver_details = result.get_solver_details()
        assert isinstance(solver_details, SnoptSolverDetails)
        elapsed_solver_time = solver_details.solve_time
        print(f"Took {elapsed_solver_time}s for IK solve.")

        print(f"SNOPT Exit Code: {solver_details.info}")

    if not result.is_success():
        if raise_error:
            raise RuntimeError("IK did not Succeed.")

        # Don't raise an error, just return None.
        return None

    return result.GetSolution(q_vars)


def solve_IK_at_pos_looking_at(
    plant: MultibodyPlant,
    plant_context: Context,
    goal_pos: np.ndarray,
    look_at: np.ndarray,
    ee_frame: RigidBodyFrame,
    q_initial: np.ndarray,
    theta_bound: float = 0.01 * np.pi,
    pos_tol: float = 0.015,
) -> np.ndarray | None:
    """
    Version of IK for GCS with no orientation constraint, asked to produce a pose that "looks at" the provided lookat vector in world space.
    Lines up its y-axis with the look-at vector.
    """

    ik = InverseKinematics(plant, plant_context)  # type: ignore
    # Add a minimum distance we must keep from all geometries in our environment
    # (this is to prevent collisions)
    # use a minimum distance (aka bound in the Drake function args) of 0.001
    # and an influence_distance_offset of 0.01
    ik.AddMinimumDistanceLowerBoundConstraint(0.001, influence_distance_offset=0.01)

    # Constrain our end effector (the gripper) to be at the goal position
    ik.AddPositionConstraint(
        ee_frame, [0, 0, 0], plant.world_frame(), goal_pos - pos_tol, goal_pos + pos_tol  # type: ignore
    )

    # Constrain angle between gripper y vector (where it's pointing) and look at direction to be small
    ik.AddAngleBetweenVectorsConstraint(
        ee_frame, [0, 1, 0], plant.world_frame(), look_at, 0, theta_bound
    )

    # get the joint space variables
    q_vars = ik.q()[:7]

    # get the program from your Inverse Kinematics object
    prog = ik.prog()

    # add a distance squared cost on the difference
    # between your initial joint locations and your joint variables
    prog.AddQuadraticErrorCost(1.0, q_initial, q_vars)

    # set an initial guess for your IK solve to your initial position
    prog.SetInitialGuess(q_vars, q_initial)

    # solve your IK program
    result = Solve(prog)
    if not result.is_success():
        raise RuntimeError("IK did not succeed")

    return result.GetSolution(q_vars)


def solve_IK_at_pos_looking_down(
    plant: MultibodyPlant,
    plant_context: Context,
    goal_pos: np.ndarray,
    ee_frame: RigidBodyFrame,
    q_initial: np.ndarray,
    theta_bound: float = 0.01 * np.pi,
    pos_tol: float = 0.015,
) -> np.ndarray | None:
    """
    Version of IK for GCS with no orientation constraint, asked to produce a pose that points downward on the z axis.
    """
    return solve_IK_at_pos_looking_at(
        plant,
        plant_context,
        goal_pos,
        [0, 0, -1],  # Down on the world Z axis
        ee_frame,
        q_initial,
        theta_bound,
        pos_tol,
    )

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
    gripper_frame = get_gripper_frame_from_plant(plant)

    ik = InverseKinematics(plant)
    q_vars = ik.q()[:7]
    prog = ik.prog()

    # TODO: Add Orientation constraint
    ik.AddOrientationConstraint(gripper_frame, RotationMatrix(), world_frame, X_WG_target.rotation(), theta_bound)

    # TODO: Add Position constraint
    ik.AddPositionConstraint(gripper_frame, [0, 0, 0], world_frame, X_WG_target.translation() - pos_tol, X_WG_target.translation() + pos_tol)  # type: ignore

    # TODO: Add Joint centering cost
    prog.AddQuadraticErrorCost(1.0, q_nominal, q_vars)  # type: ignore

    # Initial guess
    prog.SetInitialGuess(q_vars, q_nominal)  # type: ignore

    result = Solve(prog)
    if not result.is_success():
        raise RuntimeError("IK did not succeed")

    return tuple(result.GetSolution(q_vars))


def create_default_iris_option_template(
    iter_limit=4,
    collision_samples=2,
    margin=0.05,
    seed=1235,
) -> IrisOptions:
    options = IrisOptions()
    options.num_collision_infeasible_samples = collision_samples
    options.random_seed = seed
    options.require_sample_point_is_contained = True
    options.configuration_space_margin = margin
    options.iteration_limit = iter_limit

    return options


def create_default_common_iris_options_template(
    containment_point: np.ndarray | None = None,
    iter_limit=3,
    seed=1235,
    delta: float = 5e-2,
    epsilon: float = 1e-2,
    cspace_margin=1e-2,
) -> CommonSampledIrisOptions:
    """
    Documentation: https://drake.mit.edu/doxygen_cxx/classdrake_1_1planning_1_1_common_sampled_iris_options.html
    """
    common_options = CommonSampledIrisOptions()
    common_options.max_iterations = iter_limit
    common_options.verbose = False
    common_options.require_sample_point_is_contained = True
    common_options.configuration_space_margin = cspace_margin
    common_options.random_seed = seed
    common_options.delta = delta
    common_options.epsilon = epsilon
    if containment_point is not None:
        common_options.containment_points = containment_point.reshape(-1, 1)

    return common_options


def make_joint_limit_bounding_box(plant: MultibodyPlant) -> HPolyhedron:
    """
    Get joint limits from a finalized plant and return them as a configuration space bounding box.
    """
    limits = JointLimits(plant)
    lower_limit = limits.position_lower()
    upper_limit = limits.position_upper()
    return HPolyhedron.MakeBox(lower_limit, upper_limit)


def create_iris_np2_region(
    q_seed: np.ndarray,
    collision_checker: SceneGraphCollisionChecker,
    common_iris_options: CommonSampledIrisOptions,
    starting_ellipsoid_radius: float = 0.01,
    bounding_region: HPolyhedron | None = None,
    starting_ellipsoid: Hyperellipsoid | None = None,
) -> HPolyhedron:
    """
    resume_from takes precendence over starting_ellipsoid_radius.
    """
    options = IrisNp2Options()
    options.sampled_iris_options = common_iris_options

    if starting_ellipsoid is None:
        starting_ellipsoid = Hyperellipsoid.MakeHypersphere(
            starting_ellipsoid_radius, q_seed
        )

    # TODO: Support custom domains with c-space collision obstacles.
    if bounding_region is None:
        # Largest bounding region possible is our joint limits.
        bounding_region = make_joint_limit_bounding_box(
            collision_checker.model().plant()
        )

    return IrisNp2(
        collision_checker,
        starting_ellipsoid,
        bounding_region,
        options,
    )


def create_iris_zo_region(
    q_seed: np.ndarray,
    collision_checker: SceneGraphCollisionChecker,
    common_iris_options: CommonSampledIrisOptions,
    starting_ellipsoid_radius: float = 0.01,
    bounding_region: HPolyhedron | None = None,
) -> HPolyhedron:
    options = IrisZoOptions()
    options.sampled_iris_options = common_iris_options

    starting_ellipsoid = Hyperellipsoid.MakeHypersphere(
        starting_ellipsoid_radius, q_seed
    )

    # TODO: Support custom domains with c-space collision obstacles.
    if bounding_region is None:
        # Largest bounding region possible is our joint limits.
        bounding_region = make_joint_limit_bounding_box(
            collision_checker.model().plant()
        )

    return IrisZo(
        collision_checker,
        starting_ellipsoid,
        bounding_region,
        options,
    )


def create_iris_region(
    q_seed: np.ndarray,
    plant: MultibodyPlant,
    diagram: Diagram,
    diagram_context: Context,
    iris_options: IrisOptions,
) -> HPolyhedron:
    """
    Initialize an iris region from a specified seed q point.

    :param q_seed: Description
    :type q_seed: np.ndarray
    :param plant: Description
    :type plant: MultibodyPlant
    :param plant_context: Description
    :type plant_context: Context
    :param iris_options: Description
    :type iris_options: IrisOptions
    :return: Description
    :rtype: HPolyhedron
    """

    # Set seed position
    plant_context = plant.GetMyContextFromRoot(diagram_context)
    plant.SetPositions(plant_context, q_seed)
    diagram.ForcedPublish(diagram_context)

    # perform IRIS
    return IrisNp(plant, plant_context, iris_options)


def create_collision_checker_from_station(
    station: RobotDiagram,
    env_collision_padding: float = 0.0,
    self_collision_padding: float = 0.0,
    edge_step_size: float = 0.01,
    additional_robot_model_instances: List[ModelInstanceIndex] | None = None,
) -> SceneGraphCollisionChecker:
    """
    Create a SceneGraphCollisionChecker from a top-level Robot Diagram.

    :param station: RobotDiagram describing Scene. It must be a ROOT DIAGRAM, so
    do not build the additional top-level diagram from MakeHardwareStation.
    :type station: RobotDiagram
    :param additional_robot_model_instances: Additional model instances to consider as the "robot" when doing collision checking.
    Useful when using a convex hull parented to the robot and ensuring it doesn't crash into anything, for example.
    :return: Collision Checker for the scene.
    :rtype: SceneGraphCollisionChecker
    """
    # from https://stackoverflow.com/questions/76815341/can-the-scenegraphcollisionchecker-add-permanent-collision-filters-to-the-scene

    # Gripper AND Iiwa body are always part of the robot.
    robot_model_instances = [
        get_iiwa_model_instance_index(station.plant()),
        get_gripper_frame_from_plant(station.plant()).model_instance(),
    ]
    if additional_robot_model_instances is not None:
        robot_model_instances.extend(additional_robot_model_instances)

    params = CollisionCheckerParams(
        model=station,
        robot_model_instances=robot_model_instances,
        env_collision_padding=env_collision_padding,
        self_collision_padding=self_collision_padding,
        edge_step_size=edge_step_size,
    )
    return SceneGraphCollisionChecker(params)


def gcs_trajopt_from_start_to_goal(
    plant: MultibodyPlant,
    home_region: HPolyhedron,
    start_region: HPolyhedron,
    goal_region: HPolyhedron,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    debug: bool = False,
    debug_station_and_root_context: tuple[RobotDiagram, Context] | None = None,
    velocity_limit_factor=0.4,
    acceleration_limit_factor=1.0,
) -> CompositeTrajectory:
    """
    Logic for using GCS to plan through a home_region, start_region (base_region), and goal_region
    from q_start to q_goal.

    :param plant: MultibodyPlant we're planning through. Everything should be welded EXCEPT the iiwa.
    :type plant: MultibodyPlant
    :param home_region: Region we start in (q_start should be in here).
    :type home_region: HPolyhedron
    :param start_region: "Familiar" Region of empty space that we manuever through.
    :type start_region: HPolyhedron
    :param goal_region: Description Region we end in (q_goal should be in here).
    :type goal_region: HPolyhedron
    :return: iiwa trajectory (or error if nothing is found)
    :rtype: CompositeTrajectory
    """

    gcs = GcsTrajectoryOptimization(len(q_start))

    home_node = gcs.AddRegions([home_region], [], 1, name="Home Node")
    start_node = gcs.AddRegions([start_region], [], 1, name="Start Node")
    goal_node = gcs.AddRegions([goal_region], [], 1, name="Goal Node")

    start_point = Point(q_start)
    goal_point = Point(q_goal)

    source = gcs.AddRegions([start_point], [], 0, name="source")
    target = gcs.AddRegions([goal_point], [], 0, name="target")

    # Basic Connections (source -> home -> start -> goal -> target)
    gcs.AddEdges(source, home_node)
    gcs.AddEdges(home_node, start_node)
    gcs.AddEdges(start_node, goal_node)
    gcs.AddEdges(goal_node, target)

    # Skip connection nodes
    gcs.AddEdges(source, start_node)  # (source -> start -> goal -> target)
    gcs.AddEdges(home_node, goal_node)  # (source -> home -> goal -> target)

    gcs.AddTimeCost()
    gcs.AddPathLengthCost()
    gcs.AddVelocityBounds(
        plant.GetVelocityLowerLimits() * velocity_limit_factor,  # type: ignore
        plant.GetVelocityUpperLimits() * velocity_limit_factor,  # type: ignore
    )

    gcs.AddNonlinearDerivativeBounds(
        plant.GetAccelerationLowerLimits() * acceleration_limit_factor,  # type: ignore
        plant.GetAccelerationUpperLimits() * acceleration_limit_factor,  # type: ignore
        derivative_order=2,
    )

    if debug and running_as_notebook:
        show_gcs_graph(gcs.graph_of_convex_sets())

    # Standard options from PSET (not affecting performance much)
    options = GraphOfConvexSetsOptions()
    options.preprocessing = True
    options.max_rounded_paths = 10
    options.rounding_seed = 1235

    traj, result = gcs.SolvePath(source, target, options)

    if result.is_success():
        logger.info("Path found successfully!")

        if debug_station_and_root_context is not None:
            logger.info("Displaying Path Traj in Meshcat")
            visualize_position_trajectory(traj, *debug_station_and_root_context)

        return traj
    else:
        raise RuntimeError(
            f"No feasible path found. Result: {result.get_solution_result()}"
        )


def visualize_position_trajectory(
    traj: Trajectory, debug_station: RobotDiagram, debug_root_context: Context
):
    plant = debug_station.plant()
    visualizer = debug_station.GetSubsystemByName("meshcat_visualizer(illustration)")
    PublishPositionTrajectory(traj, debug_root_context, plant, visualizer)
    visualizer.ForcedPublish(visualizer.GetMyContextFromRoot(debug_root_context))


# TODO: Custom loading of station sims? Or just save and create one BIG trajectory?
def sim_trajectories(
    q_traj: Trajectory, wsg_traj: Trajectory, meshcat: Meshcat | None = None
) -> tuple[DiagramBuilder, RobotDiagram, Context]:
    """
    Create station for simulating the trajectories of an iiwa and wsg
    inside the living room.

    :param q_traj: Description
    :param wsg_traj: Description
    :param meshcat: Description
    :type meshcat: Meshcat | None
    """
    if meshcat:
        # Reset meshcat
        meshcat.Delete()

    builder_sim, station_sim = create_living_room_scene(
        meshcat, add_point_clouds=False, weld_gripper=False
    )

    # Connect up iiwa imports
    traj_q_system = builder_sim.AddSystem(TrajectorySource(q_traj))
    builder_sim.Connect(
        traj_q_system.get_output_port(0), station_sim.GetInputPort("iiwa.position")
    )

    # Connect up wsg imports
    wsg_position_source = builder_sim.AddSystem(TrajectorySource(wsg_traj))
    builder_sim.Connect(
        wsg_position_source.get_output_port(0),
        station_sim.GetInputPort("gripper.position"),
    )

    diagram_sim = builder_sim.Build()
    simulation = Simulator(diagram_sim)
    if running_as_notebook:
        simulation.set_target_realtime_rate(1.0)

    context_sim = simulation.get_mutable_context()
    diagram_sim.ForcedPublish(context_sim)

    # Record to meshcat and run simulation
    if meshcat:
        meshcat.StartRecording()

    simulation.Initialize()
    simulation.AdvanceTo(q_traj.end_time())
    # simulation.AdvanceTo(q_traj.end_time() if running_as_notebook else 0.1)

    if meshcat:
        meshcat.StopRecording()
        meshcat.PublishRecording()

    return builder_sim, station_sim, context_sim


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


def scale_gcs_trajectory(
    traj: CompositeTrajectory, speed_factor=1.0
) -> CompositeTrajectory:
    """
    Modifies the speed of a CompositeTrajectory of Bezier curves by a speed factor.
    (higher is slower.)
    """
    new_traj_segments = []
    for segment_id in range(traj.get_number_of_segments()):
        segment_curve: BezierCurve = traj.segment(segment_id)

        new_start = segment_curve.start_time() * speed_factor
        new_end = segment_curve.end_time() * speed_factor
        new_curve = BezierCurve(new_start, new_end, segment_curve.control_points())

        new_traj_segments.append(new_curve)

    return CompositeTrajectory(new_traj_segments)


def retime_gcs_trajectory(
    traj: CompositeTrajectory, duration=1.0
) -> CompositeTrajectory:
    """
    Modifies the speed of a CompositeTrajectory of Bezier curves to have a duration of `duration`.
    """
    # Assume start time is always 0 or things get weird
    assert traj.start_time() == 0

    current_duration = traj.end_time()
    return scale_gcs_trajectory(traj, duration / current_duration)


def show_gcs_graph(graph_of_convex_sets: GraphOfConvexSets) -> None:
    display(
        SVG(
            pydot.graph_from_dot_data(graph_of_convex_sets.GetGraphvizString())[
                0
            ].create_svg()
        )
    )


def _q7(q: tuple) -> np.ndarray:
    """Ensure a 7-DoF joint vector shaped (7,)."""
    return np.asarray(q, float).reshape(
        7,
    )


def create_wsg_companion_traj(
    q_traj: Trajectory, wsg_value: float
) -> PiecewisePolynomial:
    """
    Creates a companion trajectory that holds the wsg at some value for an iiwa trajectory.
    """

    # Iiwa values don't matter here
    wsg_keyframes = [
        (q_traj.start_time(), np.zeros(7), wsg_value),
        (q_traj.end_time(), np.zeros(7), wsg_value),
    ]

    _, wsg_traj = build_trajs_from_keyframes(wsg_keyframes)

    return wsg_traj


def integrate_keyframes(
    all_keyframes: list[tuple[float, np.ndarray, float]],
) -> list[tuple[float, np.ndarray, float]]:
    """
    Convert from keyframes representing duration to keyframes representing exact time.
    """
    time_acc = 0
    new_keyframes = []
    for time, q_sample, wsg_sample in all_keyframes:
        time_acc += time
        new_keyframes.append([time_acc, q_sample, wsg_sample])

    return new_keyframes


def build_trajs_from_keyframes(
    all_keyframes: list[tuple[float, np.ndarray, float]],
) -> tuple[PiecewisePolynomial, PiecewisePolynomial]:
    """
    Build iiwa and wsg trajectories from keyframes of the form (time, iiwa_state, wsg_state)
    """
    keyframe_times = [time for time, *_ in all_keyframes]
    q_samples = np.stack([_q7(sample) for _, sample, _ in all_keyframes], axis=1)
    wsg_samples = np.asarray([sample for _, _, sample in all_keyframes]).reshape(1, -1)

    q_traj = PiecewisePolynomial.FirstOrderHold(keyframe_times, q_samples)
    wsg_traj = PiecewisePolynomial.FirstOrderHold(keyframe_times, wsg_samples)

    return q_traj, wsg_traj


def find_q_goal(
    q_prepick: np.ndarray,
    goal_pos: np.ndarray,
    convex_hull_scene: SceneInfo,
) -> np.ndarray:
    """
    Find the iiwa configuration that's best for the identified goal_pos
    """
    gripper_frame = get_gripper_frame_from_plant(convex_hull_scene.plant)

    # Gripper y-axis should be pointing (roughly) downwards.
    q_sol = solve_IK_at_pos_looking_down(
        convex_hull_scene.plant,
        convex_hull_scene.plant_context,
        goal_pos,
        gripper_frame,
        q_prepick,
    )

    assert q_sol is not None
    return q_sol


####### Motion Planning functions from Main script
def generate_start_to_pick_iris_regions(
    q_initial: np.ndarray,
    q_grasp: np.ndarray,
    q_prepick: np.ndarray,
    diagram_welded: Diagram,
    context_welded: Context,
    plant_welded: MultibodyPlant,
    pick_scene_collision_checker: SceneGraphCollisionChecker,
    meshcat: Meshcat,
    generate_home_region: bool = True,
    generate_prepick_region: bool = True,
    generate_grasp_region: bool = True,
    grasp_region_epsilon=0.001,
) -> dict[str, HPolyhedron]:
    iris_regions = {}

    if generate_home_region:
        logger.info("Running Home Region IRIS")
        home_common_options = create_default_common_iris_options_template(
            q_initial, iter_limit=10, epsilon=0.02
        )
        iris_regions["home_region"] = create_iris_np2_region(
            q_initial, pick_scene_collision_checker, home_common_options
        )
        logger.info(
            "Home Region Volume: %s", calc_ellipsoid_volume(iris_regions["home_region"])
        )

        if running_as_notebook:
            AnimateIris(
                diagram_welded,
                context_welded,
                plant_welded,
                iris_regions["home_region"],
                1.0,
                meshcat,
                running_as_notebook=running_as_notebook,
            )

    if generate_grasp_region:
        # Grasp Region
        # NOTE: When in doubt, increase precision by lowering epsilon and increasing cspace_margin to get more breathing room
        # Delta is also pretty good.
        logger.info("Running Grasp Region IRIS")
        pick_grasp_common_options = create_default_common_iris_options_template(
            containment_point=q_grasp,
            iter_limit=1,
            delta=0.01,
            cspace_margin=0.03,
            epsilon=grasp_region_epsilon,
        )

        # Force q_grasp to be in there.
        pick_grasp_common_options.sample_particles_in_parallel = (
            True  # Actually helps a lot by being on idk why
        )
        pick_grasp_common_options.remove_all_collisions_possible = False
        pick_grasp_common_options.max_separating_planes_per_iteration
        pick_grasp_common_options.verbose = False

        # Can play around with increasing/decreasing tau, etc to try and increase runtime
        pick_grasp_common_options.tau = 0.6

        # TODO: No easy way to specify configuration space obstacles unfortunately,
        # but seems to not matter right now.

        iris_regions["grasp_region"] = create_iris_np2_region(
            q_grasp,
            pick_scene_collision_checker,
            pick_grasp_common_options,
            starting_ellipsoid_radius=0.01,
        )
        logger.info(
            "Grasp Region Volume: %s",
            calc_ellipsoid_volume(iris_regions["grasp_region"]),
        )

        if running_as_notebook:
            AnimateIris(
                diagram_welded,
                context_welded,
                plant_welded,
                iris_regions["grasp_region"],
                1.0,
                meshcat,
                running_as_notebook=running_as_notebook,
            )
    # Start Region
    if generate_prepick_region:
        logger.info("Running Prepick Region IRIS")
        start_common_options = create_default_common_iris_options_template(
            containment_point=q_prepick, cspace_margin=0.02
        )

        iris_regions["prepick_region"] = create_iris_np2_region(
            q_prepick, pick_scene_collision_checker, start_common_options
        )
        logger.info(
            "Prepick Region Volume: %s",
            calc_ellipsoid_volume(iris_regions["prepick_region"]),
        )

        if running_as_notebook:
            AnimateIris(
                diagram_welded,
                context_welded,
                plant_welded,
                iris_regions["prepick_region"],
                1.0,
                meshcat,
                running_as_notebook=running_as_notebook,
            )

    return iris_regions


def generate_prepick_to_place_iris_regions(
    q_initial: np.ndarray,
    q_prepick: np.ndarray,
    q_goal: np.ndarray,
    pick_iris_regions: dict[str, HPolyhedron],
    convex_hull_scene: SceneInfo,
    place_scene_collision_checker: SceneGraphCollisionChecker,
    meshcat: Meshcat,
) -> dict[str, HPolyhedron]:
    # Generate Home Region using IRIS-Zo with a bound from pick_iris_regions.
    # Really fast, could play with parameters though.
    logger.info("Running Home Region IRIS")
    place_home_iris_options = create_default_common_iris_options_template(
        containment_point=q_prepick
    )

    # Use our prepick region from our pick_plant to generate our place_home_region
    place_home_region = create_iris_zo_region(
        q_prepick,
        place_scene_collision_checker,
        place_home_iris_options,
        bounding_region=pick_iris_regions["prepick_region"],
    )

    logger.info(
        f"Old Volume: {calc_ellipsoid_volume(pick_iris_regions["prepick_region"])}"
    )
    logger.info(f"New Volume: {calc_ellipsoid_volume(place_home_region)}")

    if running_as_notebook:
        AnimateIris(
            convex_hull_scene.diagram,
            convex_hull_scene.context,
            convex_hull_scene.plant,
            place_home_region,
            1.0,
            meshcat,
            running_as_notebook=running_as_notebook,
        )

    # ### Start Region (iiwa initial position)
    # #### Iris-Zo with prior home region from free plant as a bound.

    logger.info("Running Start Region IRIS")
    place_start_iris_options = create_default_common_iris_options_template(
        containment_point=q_initial, epsilon=0.05
    )

    # Use our actual home region (centered at q_nominal) from our pick_plant to generate our place_home_region
    place_start_region = create_iris_zo_region(
        q_initial,
        place_scene_collision_checker,
        place_start_iris_options,
        bounding_region=pick_iris_regions["home_region"],
    )

    logger.info(
        f"Old Volume: {calc_ellipsoid_volume(pick_iris_regions["home_region"])}",
    )
    logger.info(f"New Volume: {calc_ellipsoid_volume(place_start_region)}")

    if running_as_notebook:
        AnimateIris(
            convex_hull_scene.diagram,
            convex_hull_scene.context,
            convex_hull_scene.plant,
            place_start_region,
            1.0,
            meshcat,
            running_as_notebook=running_as_notebook,
        )

    # ### Goal Region

    logger.info("Running Goal Region IRIS")

    # Create IRIS-NP-2 Region
    # NOTE: Try and get away with as high as an eps as you can honestly
    place_goal_iris_options = create_default_common_iris_options_template(
        q_goal, epsilon=0.05
    )
    place_goal_region = create_iris_np2_region(
        q_goal, place_scene_collision_checker, place_goal_iris_options
    )
    logger.info(
        "Goal Region Volume: %s",
        calc_ellipsoid_volume(place_goal_region),
    )

    if running_as_notebook:
        AnimateIris(
            convex_hull_scene.diagram,
            convex_hull_scene.context,
            convex_hull_scene.plant,
            place_goal_region,
            1.0,
            meshcat,
            running_as_notebook=running_as_notebook,
        )

    # ## GCS Motion Planning

    place_iris_regions = {
        "home_region": place_home_region,
        "start_region": place_start_region,
        "goal_region": place_goal_region,
    }

    return place_iris_regions


def make_full_traj(
    q_initial: np.ndarray,
    q_grasp: np.ndarray,
    q_prepick: np.ndarray,
    q_goal: np.ndarray,
    q_pick_traj: CompositeTrajectory,
    wsg_pick_traj: PiecewisePolynomial,
    q_place_traj: CompositeTrajectory,
    wsg_place_traj: PiecewisePolynomial,
    gripper_open_val: float,
    gripper_closed_val: float,
    pause_before_action: float = 0.5,  # pause BEFORE close/open
    pause_after_action: float = 0.5,  # pause AFTER  close/open
    prepick_time: float = 0.5,
    reset_time: float = 1,  # How much time we give ourselves to reset back to our initial position
) -> Tuple[CompositeTrajectory, CompositeTrajectory]:

    # Grab object before moving.
    all_start_keyframes = [
        (0, q_grasp, gripper_open_val),
        (pause_before_action, q_grasp, gripper_open_val),
        (pause_before_action, q_grasp, gripper_closed_val),
        (prepick_time, q_prepick, gripper_closed_val),
    ]
    all_start_keyframes = integrate_keyframes(all_start_keyframes)

    q_start_traj, wsg_start_traj = build_trajs_from_keyframes(all_start_keyframes)

    # Drop object, then manuever back to start position
    all_end_keyframes = [
        (0, q_goal, gripper_closed_val),
        (pause_after_action, q_goal, gripper_closed_val),
        (pause_after_action, q_goal, gripper_open_val),
        (pause_after_action, q_goal, gripper_open_val),
        (reset_time, q_initial, gripper_open_val),
    ]

    all_end_keyframes = integrate_keyframes(all_end_keyframes)

    q_end_traj, wsg_end_traj = build_trajs_from_keyframes(all_end_keyframes)

    # Use our original pick trajectories + our place trajectories
    full_q_traj = CompositeTrajectory.AlignAndConcatenate(
        [q_pick_traj, q_start_traj, q_place_traj, q_end_traj]
    )
    full_wsg_traj = CompositeTrajectory.AlignAndConcatenate(
        [wsg_pick_traj, wsg_start_traj, wsg_place_traj, wsg_end_traj]
    )

    return full_q_traj, full_wsg_traj
