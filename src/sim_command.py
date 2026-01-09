from typing import Tuple
from defs import PickPlaceCommandType, SceneInfo
from grasps import compute_prepick_pose, sample_grasp
from helpers import (
    SetStationConfiguration,
    convert_drake_pc_to_trimesh_pc,
    create_convex_hull_sdf,
    create_living_room_scene,
    get_all_camera_images,
    get_iiwa_model_instance_index,
    save_meshcat_html,
    suspend_meshcat,
)
from model import (
    GroundedSAMContext,
    convert_grounded_SAM_output_to_masked_pcs,
    plot_grounded_sam_results,
    run_grounded_model_for_each_image,
)
from motion_planning import (
    find_q_goal,
    gcs_trajopt_from_start_to_goal,
    generate_prepick_to_place_iris_regions,
    generate_start_to_pick_iris_regions,
)
from reconciliation import (
    get_bbox_from_drake_pc,
    get_pick_obj_point_cloud,
    get_place_goal_pos,
    get_place_loc_point_cloud,
)
from scene_setup import (
    create_welded_scene,
    get_pick_collision_checker,
    get_place_collision_checker,
    reset_plant_to_q_nominal,
)
from visualization import (
    display_convex_hull_meshcat,
    display_grasp_candidate,
    visualize_pick_point_clouds,
    visualize_place_bbox,
    visualize_place_location,
    visualize_place_point_clouds,
    visualize_q_goal,
)

from manipulation import running_as_notebook

import numpy as np
import trimesh
from pydrake.all import (
    BezierCurve,
    CompositeTrajectory,
    Context,
    DiagramBuilder,
    LoadIrisRegionsYamlFile,
    PiecewisePolynomial,
    PointCloud,
    RigidTransform,
    RobotDiagram,
    SaveIrisRegionsYamlFile,
    Meshcat,
    Simulator,
    Trajectory,
    TrajectorySource,
)

import time

from pathlib import Path

# Implement logging
import logging

logger = logging.getLogger(__name__)


def sim_trajectories(
    q_traj: Trajectory,
    wsg_traj: Trajectory,
    meshcat: Meshcat | None = None,
    resume_from_scene: SceneInfo | None = None,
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

    if resume_from_scene is not None:
        # Copy over plant positions and velocities
        plant_sim = station_sim.plant()
        plant_sim_context = station_sim.plant().GetMyContextFromRoot(context_sim)

        plant_sim.SetPositions(
            plant_sim_context,
            resume_from_scene.plant.GetPositions(resume_from_scene.plant_context),
        )

        plant_sim.SetVelocities(
            plant_sim_context,
            resume_from_scene.plant.GetVelocities(resume_from_scene.plant_context),
        )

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


def _q7(q: tuple | np.ndarray) -> np.ndarray:
    """Ensure a 7-DoF joint vector shaped (7,)."""
    return np.asarray(q, float).reshape(
        7,
    )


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


def execute_and_simulate_command(
    command: PickPlaceCommandType,
    sam_context: GroundedSAMContext,
    main_scene: SceneInfo,
    *,
    iiwa_q_initial: np.ndarray,
    debug: bool,
    debug_save_dir: Path,
    gripper_open_val: float,
    gripper_close_val: float,
    place_z_offset: float,
    grasp_samples: int,
    grasp_iris_region_epsilon: float,
    pick_iris_regions_save_path: Path,
    use_iris_cache: bool,
    pick_velocity_limit_factor: float,
    place_velocity_limit_factor: float,
    meshcat: Meshcat,
):
    start_time = time.perf_counter()

    target_obj_text_prompt, place_text_prompt = command
    logger.info(
        f'Executing Command [Pick "{target_obj_text_prompt}", Place on "{place_text_prompt}"]'
    )

    # Render Images from Cameras
    logger.info("Rendering Scene Images")

    cameras = ["camera0", "camera1", "camera2", "camera3"]
    camera_images = get_all_camera_images(
        main_scene.station,
        main_scene.station_context,
        cameras,
        debug,
        debug_save_dir / "camera_rgb_image_plot.png",
    )

    reset_plant_to_q_nominal(main_scene)

    # Evaluate Perception Model on Images
    logger.info(
        "Running Perception Model to find Target Object (%s):", target_obj_text_prompt
    )

    pick_obj_grounded_sam_results = run_grounded_model_for_each_image(
        grounded_sam_context=sam_context,
        images=camera_images,
        text_prompt=target_obj_text_prompt,
    )
    if debug:
        plot_grounded_sam_results(
            cameras,
            camera_images,
            pick_obj_grounded_sam_results,
            debug_save_dir / "grounded_sam_result_plot_pick_obj.png",
        )

    # Masking out Point Clouds

    cam_point_clouds_pick_obj: dict[str, PointCloud] = (
        convert_grounded_SAM_output_to_masked_pcs(
            cameras,
            pick_obj_grounded_sam_results,
            main_scene.station,
            main_scene.context,
        )
    )
    logger.debug("Target Object Camera Point Clouds: %s", cam_point_clouds_pick_obj)

    model_point_cloud = get_pick_obj_point_cloud(cam_point_clouds_pick_obj)
    visualize_pick_point_clouds(meshcat, cam_point_clouds_pick_obj, model_point_cloud)

    # ## Trimesh Sampling of Points to find Antipodal Grasps

    model_convex_hull: trimesh.Trimesh = convert_drake_pc_to_trimesh_pc(
        model_point_cloud
    ).convex_hull
    display_convex_hull_meshcat(meshcat, model_convex_hull)

    # ### Create Welded Scene
    welded_scene = create_welded_scene(meshcat, main_scene)
    X_WObject = (
        RigidTransform()
    )  # Use the identity transform since the object is already in world space

    logger.info("Sampling Grasps")
    X_WGsampled, _, q_grasp, q_prepick = sample_grasp(
        model_convex_hull,
        X_WObject,
        welded_scene.plant,
        iiwa_q_initial,
        welded_scene.plant_context,
        grasp_samples,
        seed=10,
        plot_output=False,
    )

    display_grasp_candidate(meshcat, X_WGsampled, q_grasp, main_scene)

    # Run Perception Model to find Place location
    # Reset robot configuration
    reset_plant_to_q_nominal(main_scene)

    logger.info(
        "Running Perception Model to find Place location (%s)", place_text_prompt
    )

    place_loc_grounded_sam_results = run_grounded_model_for_each_image(
        grounded_sam_context=sam_context,
        images=camera_images,
        text_prompt=place_text_prompt,
    )
    if debug:
        plot_grounded_sam_results(
            cameras,
            camera_images,
            place_loc_grounded_sam_results,
            debug_save_dir / "grounded_sam_result_plot_place_loc.png",
        )

    cam_point_clouds_place: dict[str, PointCloud] = (
        convert_grounded_SAM_output_to_masked_pcs(
            cameras,
            place_loc_grounded_sam_results,
            main_scene.station,
            main_scene.context,
        )
    )

    logger.debug("Place Location Point Clouds:", cam_point_clouds_place)

    place_loc_pc = get_place_loc_point_cloud(cam_point_clouds_place)
    visualize_place_point_clouds(meshcat, cam_point_clouds_place, place_loc_pc)

    place_loc_bounding_box = get_bbox_from_drake_pc(place_loc_pc)
    full_goal_pos_place = get_place_goal_pos(place_loc_bounding_box, place_z_offset)

    visualize_place_location(meshcat, full_goal_pos_place)
    visualize_place_bbox(meshcat, place_loc_bounding_box)

    if debug:
        # Quickly save meshcat output with iiwa in grasp configuration
        SetStationConfiguration(
            q_grasp, gripper_open_val, main_scene.plant_context, main_scene.plant
        )
        main_scene.diagram.ForcedPublish(main_scene.context)

        html_save_dir = debug_save_dir / "perception_results_meshcat.html"
        save_meshcat_html(meshcat, html_save_dir)
        logger.info(
            "Saved Meshcat Results from Perception Pipeline at '%s'",
            html_save_dir.absolute(),
        )

    # Reset robot configuration to its nominal one
    logger.info("Building Start -> Pick IRIS Regions")
    reset_plant_to_q_nominal(main_scene)

    # Run GCS Motion Planning to Grasp
    pick_scene_collision_checker = get_pick_collision_checker(
        main_scene.plant, main_scene.plant_context
    )

    # ## Motion Planning between Initial to Grasp
    using_home_cache = use_iris_cache
    pick_iris_regions = generate_start_to_pick_iris_regions(
        iiwa_q_initial,
        q_grasp,
        q_prepick,
        welded_scene.diagram,
        welded_scene.context,
        welded_scene.plant,
        pick_scene_collision_checker,
        meshcat,
        generate_home_region=(not using_home_cache),
        grasp_region_epsilon=grasp_iris_region_epsilon,
    )

    if using_home_cache:
        logger.info("Loading Home IRIS Region from Cache")
        logger.debug(f"Cache Location: {pick_iris_regions_save_path.absolute()}")
        pick_iris_regions_cache = LoadIrisRegionsYamlFile(pick_iris_regions_save_path)
        # Reuse the home region from our cache.
        pick_iris_regions["home_region"] = pick_iris_regions_cache["home_region"]

    # Save Cache
    SaveIrisRegionsYamlFile(pick_iris_regions_save_path, pick_iris_regions)
    logger.debug(f"Saved Cache to Location: {pick_iris_regions_save_path.absolute}")

    q_pick_traj = gcs_trajopt_from_start_to_goal(
        welded_scene.plant,
        pick_iris_regions["home_region"],
        pick_iris_regions["prepick_region"],
        pick_iris_regions["grasp_region"],
        iiwa_q_initial,
        q_grasp,
        debug=True,
        debug_station_and_root_context=(welded_scene.station, welded_scene.context),
        velocity_limit_factor=pick_velocity_limit_factor,
    )
    wsg_pick_traj = create_wsg_companion_traj(q_pick_traj, gripper_open_val)

    # TODO: Use planned prepick trajectory? Doesn't seem useful since it's so basic it can be done naively but idk
    # q_pick_to_prepick_traj = gcs_trajopt_from_start_to_goal(plant_welded, iris_regions["grasp_region"], iris_regions["home_region"], iris_regions["prepick_region"],
    #                                q_grasp, q_prepick, debug=True, debug_station_and_root_context=(station_welded, context_welded))

    # Simulate Motion
    # Make a new plant
    if debug:
        logger.info("Simulating Start to Grasp Trajectory")
        reset_plant_to_q_nominal(main_scene)
        builder_sim, station_sim, sim_context = sim_trajectories(
            q_pick_traj, wsg_pick_traj, meshcat, main_scene
        )
        html_save_dir = debug_save_dir / "start_to_grasp_meshcat.html"
        logger.debug(f"Saving Meshcat output to {html_save_dir}")
        save_meshcat_html(meshcat, html_save_dir)

    logger.info("Building Pick -> Place IRIS Regions")

    # Really quickly ensure that the plant is in its grasp config before creating the SDF
    # and that our main plant is also set the same way on import to avoid SDF creation mismatches.
    q_pick_goal = q_grasp
    welded_scene.plant.SetPositions(welded_scene.plant_context, q_pick_goal)
    main_scene.plant.SetPositions(
        main_scene.plant_context,
        get_iiwa_model_instance_index(main_scene.plant),
        q_pick_goal,
    )

    centered_convex_sdf_path = create_convex_hull_sdf(
        model_convex_hull,
        welded_scene.plant,
        welded_scene.plant_context,
        mesh_padding_scale=1.2,
    )

    meshcat.Delete()

    # Create our Scene where the convex hull is welded to our gripper for planning
    convex_hull_welded_gripper_scene = create_welded_scene(
        meshcat, main_scene, centered_convex_sdf_path, q_grasp
    )

    # ### Put Test-Weld Plant in prepick position
    X_WG_prepick = compute_prepick_pose(X_WGsampled)
    convex_hull_welded_gripper_scene.plant.SetPositions(
        convex_hull_welded_gripper_scene.plant_context, q_prepick
    )
    convex_hull_welded_gripper_scene.diagram.ForcedPublish(
        convex_hull_welded_gripper_scene.context
    )

    # Solve for our goal configuration when we're placing and display it in meshcat
    q_goal = find_q_goal(
        q_prepick, full_goal_pos_place, convex_hull_welded_gripper_scene
    )
    visualize_q_goal(convex_hull_welded_gripper_scene, meshcat, q_goal)

    # ## IRIS Region Creation
    # ### Create Second Welded Station for Building IRIS Regions
    place_scene_collision_checker = get_place_collision_checker(
        main_scene.plant,
        main_scene.plant_context,
        centered_convex_sdf_path,
        q_grasp,
    )

    place_iris_regions = generate_prepick_to_place_iris_regions(
        iiwa_q_initial,
        q_prepick,
        q_goal,
        pick_iris_regions,
        convex_hull_welded_gripper_scene,
        place_scene_collision_checker,
        meshcat,
    )

    q_place_traj = gcs_trajopt_from_start_to_goal(
        convex_hull_welded_gripper_scene.plant,
        place_iris_regions["home_region"],
        place_iris_regions["start_region"],
        place_iris_regions["goal_region"],
        q_prepick,
        q_goal,
        debug=True,
        debug_station_and_root_context=(
            convex_hull_welded_gripper_scene.station,
            convex_hull_welded_gripper_scene.context,
        ),
        velocity_limit_factor=place_velocity_limit_factor,
    )
    wsg_place_traj = create_wsg_companion_traj(q_place_traj, gripper_close_val)

    # # Putting Everything together and Final Sim

    full_q_traj, full_wsg_traj = make_full_traj(
        iiwa_q_initial,
        q_grasp,
        q_prepick,
        q_goal,
        q_pick_traj,
        wsg_pick_traj,
        q_place_traj,
        wsg_place_traj,
        gripper_open_val,
        gripper_close_val,
    )

    # Final Simulation
    logger.info("Simulating Start -> Pick -> Place Trajectory")
    reset_plant_to_q_nominal(main_scene)
    builder_sim, station_sim, sim_context = sim_trajectories(
        full_q_traj, full_wsg_traj, meshcat, main_scene
    )
    logger.info("Simulation completed successfully!")

    if debug:
        logger.info("Saving full simulation of this command's execution:")
        full_sim_html_save_path = debug_save_dir / "full_pick_to_place_sim_meshcat.html"

        save_meshcat_html(meshcat, full_sim_html_save_path)
        logger.debug("HTML Save path: %s", full_sim_html_save_path)

    # Set the plant to have the final sim positions and return our final trajectories
    final_sim_positions = station_sim.plant().GetPositions(
        station_sim.plant().GetMyContextFromRoot(sim_context)
    )
    final_sim_velocities = station_sim.plant().GetVelocities(
        station_sim.plant().GetMyContextFromRoot(sim_context)
    )

    end_time = time.perf_counter()
    logger.info(f"Command Execution took {(end_time - start_time):.2f}s")

    return full_q_traj, full_wsg_traj, final_sim_positions, final_sim_velocities


def scale_gcs_trajectory(
    traj: CompositeTrajectory, speed_factor=1.0
) -> CompositeTrajectory:
    """
    Modifies the speed of a CompositeTrajectory of Bezier curves by a speed factor.
    (higher is slower.)
    """
    new_traj_segments = []
    for segment_id in range(traj.get_number_of_segments()):
        segment_curve = traj.segment(segment_id)
        assert isinstance(segment_curve, BezierCurve)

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
