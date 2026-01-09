from defs import PickPlaceCommandType, SceneInfo
from grasps import compute_prepick_pose, sample_grasp
from helpers import (
    SetStationConfiguration,
    convert_drake_pc_to_trimesh_pc,
    create_convex_hull_sdf,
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
    create_wsg_companion_traj,
    find_q_goal,
    gcs_trajopt_from_start_to_goal,
    generate_prepick_to_place_iris_regions,
    generate_start_to_pick_iris_regions,
    make_full_traj,
    sim_trajectories,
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


import numpy as np
import trimesh
from pydrake.all import (
    LoadIrisRegionsYamlFile,
    PointCloud,
    RigidTransform,
    SaveIrisRegionsYamlFile,
    Meshcat,
)


from pathlib import Path

# Implement logging
import logging

logger = logging.getLogger(__name__)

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
    use_iris_cache_on_first_iter: bool,
    pick_velocity_limit_factor: float,
    place_velocity_limit_factor: float,
    meshcat: Meshcat,
):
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
    using_home_cache = use_iris_cache_on_first_iter and True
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
        pick_iris_regions_cache = LoadIrisRegionsYamlFile(pick_iris_regions_save_path)
        # Reuse the home region from our cache.
        pick_iris_regions["home_region"] = pick_iris_regions_cache["home_region"]

    # Save Cache
    SaveIrisRegionsYamlFile(pick_iris_regions_save_path, pick_iris_regions)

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
        builder_sim, station_sim, sim_context = sim_trajectories(
            q_pick_traj, wsg_pick_traj, meshcat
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

    # current_sim_positions = plant_sim.GetPositions(plant_sim_context)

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
    builder_sim, station_sim, sim_context = sim_trajectories(
        full_q_traj, full_wsg_traj, meshcat
    )
    save_meshcat_html(meshcat, debug_save_dir / "full_pick_to_place_sim_meshcat.html")

    suspend_meshcat(meshcat)
