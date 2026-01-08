# Main Script for interacting with Pick and Place System
# TODO: Define Commands, and implement main loop.
# TODO: Add YAML caching for faster region generation

from pydrake.all import (
    StartMeshcat,
    PointCloud,
    RigidTransform,
    Sphere,
    Rgba,
    Concatenate,
    ReadObjToTriangleSurfaceMesh,
    LoadIrisRegionsYamlFile,
    SaveIrisRegionsYamlFile,
    CompositeTrajectory,
    Meshcat,
    RobotDiagram,
    Diagram,
    Context,
    MultibodyPlant,
    DiagramBuilder,
    SceneGraphCollisionChecker,
    HPolyhedron,
    PiecewisePolynomial,
)

from manipulation.meshcat_utils import AddMeshcatTriad

from manipulation import running_as_notebook


import logging
import sys

from model import (
    create_grounded_SAM_model,
    run_grounded_model_for_each_image,
    convert_grounded_SAM_output_to_masked_pcs,
    plot_grounded_sam_results,
)
from helpers import (
    calc_ellipsoid_volume,
    convert_drake_pc_to_trimesh_pc,
    SetStationConfiguration,
    create_living_room_scene,
    create_welded_living_room_scene,
    create_convex_hull_sdf,
    get_all_camera_images,
    get_gripper_frame_from_plant,
    get_iiwa_q_nominal,
    random_RGBA,
    get_iiwa_model_instance_index,
    get_convex_hull_model_index,
    save_meshcat_html,
)
from grasps import sample_grasp, compute_prepick_pose
from motion_planning import (
    solve_IK_at_pos_looking_down,
    AnimateIris,
    integrate_keyframes,
    create_wsg_companion_traj,
    gcs_trajopt_from_start_to_goal,
    build_trajs_from_keyframes,
    sim_trajectories,
    create_default_common_iris_options_template,
    create_iris_np2_region,
    create_collision_checker_from_station,
    create_iris_zo_region,
)
from reconciliation import prune_outliers_from_pc_with_KDTree, reconcile_point_clouds

import trimesh

import os
from pathlib import Path
import numpy as np

from typing import Tuple, Callable, NamedTuple

# Structure: (pick command, place command)
PickPlaceCommandType = Tuple[str, str]


class SceneInfo(NamedTuple):
    """
    Contains all the information and necessary context needed when a scene is created.
    """

    builder: DiagramBuilder
    diagram: Diagram
    context: Context
    station: RobotDiagram
    station_context: Context
    plant: MultibodyPlant
    plant_context: Context


def create_main_scene(meshcat: Meshcat) -> SceneInfo:
    """
    This is our main source of truth throughout our command execution.
    Also force publishes our context to meshcat.
    """
    logger.info("Creating Standard Living Room Scene")

    builder, station = create_living_room_scene(meshcat, add_point_clouds=True)
    diagram = builder.Build()

    logger.debug("Publishing Living Room Scene to Meshcat")
    context = diagram.CreateDefaultContext()
    diagram.ForcedPublish(context)

    station_context = diagram.GetSubsystemContext(station, context)

    plant = station.plant()
    plant_context = plant.GetMyContextFromRoot(context)
    return SceneInfo(
        builder, diagram, context, station, station_context, plant, plant_context
    )


def create_welded_scene(
    meshcat: Meshcat,
    main_scene_info: SceneInfo,
    convex_hull_sdf_path: Path | None = None,
    q_start: np.ndarray | None = None,
) -> SceneInfo:
    logger.info("Creating Welded Plant")
    builder_welded, station_welded = create_welded_living_room_scene(
        meshcat,
        copy_state_from_plant_and_context=(
            main_scene_info.plant,
            main_scene_info.plant_context,
        ),
        convex_hull_sdf=convex_hull_sdf_path,
    )
    diagram_welded = builder_welded.Build()

    # publish the diagram with some default context
    context_welded = diagram_welded.CreateDefaultContext()

    plant_welded = station_welded.plant()
    plant_context_welded = plant_welded.GetMyContextFromRoot(context_welded)

    if q_start is not None:
        plant_welded.SetPositions(plant_context_welded, q_start)

    diagram_welded.ForcedPublish(context_welded)

    return SceneInfo(
        builder_welded,
        diagram_welded,
        context_welded,
        station_welded,
        station_welded.GetMyContextFromRoot(context_welded),
        plant_welded,
        plant_context_welded,
    )


def reset_plant_to_q_nominal(scene: SceneInfo):
    """
    Reset robot configuration and force publish the result to meshcat.
    """
    q_nominal = get_iiwa_q_nominal()
    SetStationConfiguration(q_nominal, 0, scene.plant_context, scene.plant)
    scene.diagram.ForcedPublish(scene.context)
    logger.debug(f"Reset Robot Config to {q_nominal}")


def setup_grounded_sam():
    logger.info("Initializing Perception Model")

    sam2_checkpoint = "./Grounded_SAM_2/checkpoints/sam2.1_hiera_tiny.pt"
    sam2_model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
    # Switched to "base" from "tiny" model, seems to work slightly better.
    # grounding_model = "IDEA-Research/grounding-dino-base" # Works for "mustard bottle command"
    grounding_model = (
        "IDEA-Research/grounding-dino-tiny"  # Works for "blue can" command
    )

    device = "mps"  # M1 Mac Metal Performance Shader acceleration
    grounded_sam_context = create_grounded_SAM_model(
        sam2_checkpoint=sam2_checkpoint,
        sam2_model_cfg=sam2_model_cfg,
        grounding_model=grounding_model,
        device=device,
    )

    return grounded_sam_context


def suspend_meshcat(meshcat: Meshcat, button_name="Quit"):
    """
    Pause execution of program to wait for user input on meshcat.
    """
    print(f"Press the '{button_name}' button in Meshcat to continue.")
    meshcat.AddButton(button_name, "Escape")

    while meshcat.GetButtonClicks(button_name) < 1:
        pass

    meshcat.DeleteButton(button_name)


def get_place_collision_checker(
    plant: MultibodyPlant,
    plant_context: Context,
    centered_convex_sdf_path: Path,
    q_for_loading_convex_hull: np.ndarray,
):
    """
    q_for_convex_hull is to ensure that it stays at the same position it was saved at,
    since the convex hull is parented to the iiwa.
    """
    # TODO: There's certainly some side effect shenanigans that depend on plant having the right positions
    # so I'm just enforcing it outright
    SetStationConfiguration(
        q_for_loading_convex_hull,
        0,
        plant_context,
        plant,
    )

    # DON'T build full diagram so that the RobotDiagram remains the root (needed for a collision checker).
    logger.info("Creating Place Collision Checker")
    _, iris_station_place = create_welded_living_room_scene(
        meshcat=None,
        copy_state_from_plant_and_context=(plant, plant_context),
        convex_hull_sdf=centered_convex_sdf_path,
    )

    convex_hull_id = get_convex_hull_model_index(iris_station_place.plant())
    place_scene_collision_checker = create_collision_checker_from_station(
        iris_station_place,
        env_collision_padding=0,
        edge_step_size=0.01,
        additional_robot_model_instances=[convex_hull_id],
    )

    return place_scene_collision_checker


def get_pick_collision_checker(plant, plant_context):
    # DON'T build full diagram so that the RobotDiagram remains the root (needed for a collision checker).
    logger.info("Creating Pick Collision Checker")
    _, iris_station_pick = create_welded_living_room_scene(
        meshcat=None, copy_state_from_plant_and_context=(plant, plant_context)
    )

    pick_scene_collision_checker = create_collision_checker_from_station(
        iris_station_pick, env_collision_padding=0, edge_step_size=0.01
    )

    return pick_scene_collision_checker


# Save model (for debugging)
def save_convex_hull(
    model_convex_hull: trimesh.Trimesh,
    save_path: str = "./media/model_convex_hull.obj",
) -> Path:
    obj_file_info = trimesh.exchange.obj.export_obj(model_convex_hull)  # type: ignore
    obj_save_path = Path(save_path)
    with open(obj_save_path, "w") as file:
        file.write(obj_file_info)
        logger.debug("Wrote Target Object convex hull to %s", obj_save_path.absolute())
    return obj_save_path


# Displaying the a convex hull in meshcat
def display_convex_hull_meshcat(meshcat: Meshcat, model_convex_hull: trimesh.Trimesh):
    obj_save_path = save_convex_hull(model_convex_hull)
    drake_convex_hull = ReadObjToTriangleSurfaceMesh(obj_save_path)
    meshcat.SetObject(
        "pick/segmented_obj_convex_hull",
        drake_convex_hull,
        rgba=Rgba(1.0, 1.0, 1.0, 1.0),
        wireframe=False,
    )
    logger.debug("Showing Target Object Convex Hull in Meshcat")
    if running_as_notebook:
        model_convex_hull.show()


def display_grasp_candidate(
    meshcat: Meshcat,
    X_WGsampled: RigidTransform,
    q_grasp: np.ndarray,
    main_scene: SceneInfo,
):
    logger.info("Displaying Grasp Candidate in Meshcat.")
    # Meshcat Triad of the Gripper Pose
    # (Green axis (Y) should point down into the object)
    AddMeshcatTriad(meshcat, "Gripper Pos", X_PT=X_WGsampled, opacity=0.5)

    # Simulate an open gripper
    SetStationConfiguration(q_grasp, 0.1, main_scene.plant_context, main_scene.plant)
    main_scene.diagram.ForcedPublish(main_scene.context)


def visualize_pick_point_clouds(
    meshcat: Meshcat,
    cam_point_clouds_pick_obj: dict[str, PointCloud],
    model_point_cloud: PointCloud,
):
    logger.info("Showing Pick Point Clouds in Meshcat")
    # visualize our point clouds
    for i, (cam_name, masked_pc) in enumerate(cam_point_clouds_pick_obj.items()):
        # visualize the point clouds
        meshcat.SetObject(
            f"pick/target_object_masked_pcs/{cam_name}",
            masked_pc.VoxelizedDownSample(voxel_size=0.005),
            point_size=0.005,
            rgba=random_RGBA(),
        )  # type: ignore

    meshcat.SetObject(
        "pick/target_object_point_cloud",
        model_point_cloud,
        point_size=0.05,
        rgba=Rgba(1, 0, 0),
    )  # type: ignore


# visualize the masked point clouds and the concatenated ones
def visualize_place_point_clouds(
    meshcat: Meshcat,
    cam_point_clouds_place: dict[str, PointCloud],
    down_sampled_pcd_place: PointCloud,
):
    for i, (pc_name, masked_pc) in enumerate(cam_point_clouds_place.items()):
        # visualize the point clouds
        meshcat.SetObject(
            f"place/place_loc_masked_pcs/{pc_name}",
            masked_pc.VoxelizedDownSample(voxel_size=0.005),
            point_size=0.005,
            rgba=random_RGBA(),
        )  # type: ignore

    meshcat.SetObject(
        "place/place_loc_point_cloud",
        down_sampled_pcd_place,
        point_size=0.05,
        rgba=Rgba(0, 1, 0),
    )  # type: ignore


def visualize_place_location(meshcat: Meshcat, full_goal_pos_place: np.ndarray):
    meshcat.SetObject("place/place_location", Sphere(0.02), random_RGBA())
    meshcat.SetTransform("place/place_location", RigidTransform(full_goal_pos_place))


def visualize_place_bbox(meshcat: Meshcat, place_bbox: trimesh.Trimesh):
    meshcat.SetTriangleMesh(
        "place/place_loc_bbox",
        place_bbox.vertices.T,
        place_bbox.faces.T,
        wireframe=True,
        wireframe_line_width=1.0,
    )


def visualize_q_goal(convex_hull_scene: SceneInfo, meshcat: Meshcat, q_sol: np.ndarray):
    gripper_frame_test_weld = get_gripper_frame_from_plant(convex_hull_scene.plant)

    convex_hull_scene.plant.SetPositions(convex_hull_scene.plant_context, q_sol)
    X_WGfinal = gripper_frame_test_weld.CalcPoseInWorld(convex_hull_scene.plant_context)
    AddMeshcatTriad(meshcat, "goal_config", X_PT=X_WGfinal, opacity=0.5)


#### Reconciliation


def get_pick_obj_point_cloud(
    cam_point_clouds_pick_obj: dict[str, PointCloud],
    voxel_size=0.005,
    aggressive_filter_thresh=0.004,
) -> PointCloud:
    """
    Consolidate point clouds, reconcile, and downsample to get our final point cloud
    for our target object.
    """
    downsampled_pcs = {
        cam: v.VoxelizedDownSample(voxel_size=voxel_size)
        for cam, v in cam_point_clouds_pick_obj.items()
    }
    # Initial outlier pruning
    trimmed_pcs = [
        prune_outliers_from_pc_with_KDTree(pc, radius=0.01, min_neighbors=2)
        for pc in downsampled_pcs.values()
    ]
    # Reconcile point clouds
    target_object_pcs, remaining_pc_indices_pick = reconcile_point_clouds(
        trimmed_pcs, radius=0.01, overlap_thresh=0.2
    )

    # What camera point cloud indices are remaining?
    remaining_pc_names_pick_obj = [
        pc_name
        for i, pc_name in enumerate(cam_point_clouds_pick_obj.keys())
        if i in remaining_pc_indices_pick
    ]
    logger.info(
        f"{len(remaining_pc_indices_pick)} Point Clouds remaining after Reconciliation."
    )
    logger.debug(f"Remaining Point Clouds: {remaining_pc_names_pick_obj}")

    merged_pcd = Concatenate(target_object_pcs)

    # Further outlier pruning
    down_sampled_pcd = merged_pcd.VoxelizedDownSample(voxel_size=voxel_size)
    down_sampled_pcd = prune_outliers_from_pc_with_KDTree(
        down_sampled_pcd, radius=aggressive_filter_thresh, min_neighbors=2
    )

    return down_sampled_pcd


# Downsample and trim point clouds
def get_place_loc_point_cloud(
    cam_point_clouds_place: dict[str, PointCloud],
    voxel_size=0.005,
    aggressive_filter_thresh=0.005,
):
    downsampled_place_pcs = [
        pc.VoxelizedDownSample(voxel_size=voxel_size)
        for pc in cam_point_clouds_place.values()
    ]
    trimmed_place_pcs = [
        prune_outliers_from_pc_with_KDTree(pc, radius=0.01, min_neighbors=2)
        for pc in downsampled_place_pcs
    ]

    # Reconcile point clouds
    place_location_pcs, remaining_place_pc_indices = reconcile_point_clouds(
        trimmed_place_pcs, radius=0.01, overlap_thresh=0.2
    )

    # What camera point cloud indices are remaining?
    remaining_pc_names_place = [
        pc_name
        for i, pc_name in enumerate(cam_point_clouds_place.keys())
        if i in remaining_place_pc_indices
    ]
    logger.debug(f"Remaining Point Clouds: {remaining_pc_names_place}")
    logger.info(
        f"{len(remaining_pc_names_place)} Point Clouds remaining after Reconciliation."
    )

    merged_pcd_place = Concatenate(place_location_pcs)

    # Further outlier pruning
    # TODO: merged_pcd_place on its own does better actually (for "white box bin.").
    # Maybe reduce processing?
    down_sampled_pcd_place = merged_pcd_place.VoxelizedDownSample(voxel_size=voxel_size)
    down_sampled_pcd_place = prune_outliers_from_pc_with_KDTree(
        down_sampled_pcd_place, radius=aggressive_filter_thresh, min_neighbors=2
    )

    return down_sampled_pcd_place


def get_bbox_from_drake_pc(pc: PointCloud):
    trimesh_place_pc = convert_drake_pc_to_trimesh_pc(pc)
    place_loc_bounding_box: trimesh.primitives.Box = trimesh_place_pc.bounding_box
    return place_loc_bounding_box


def get_place_goal_pos(place_loc_bounding_box: trimesh.Trimesh, z_offset: float):
    bbox_verts = place_loc_bounding_box.vertices
    assert isinstance(bbox_verts, np.ndarray)
    z_verts = bbox_verts[:, 2]
    xy_verts = bbox_verts[:, 0:2]

    x_goal_pos, y_goal_pos = np.mean(xy_verts, axis=0)
    z_goal_pos = float(np.max(z_verts))

    x_offset = 0
    full_goal_pos_place = np.array(
        [x_goal_pos + x_offset, y_goal_pos, z_goal_pos + z_offset]
    )

    return full_goal_pos_place


def find_q_goal(
    q_prepick: np.ndarray,
    goal_pos: np.ndarray,
    convex_hull_scene: SceneInfo,
) -> np.ndarray:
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


####### MOTION PLANNING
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


######### Constants
DEBUG = False
Q_INITIAL = np.array(get_iiwa_q_nominal())  # Initial Q configuration of iiwa.
DEBUG_SAVE_DIR = Path("./media/debug")
LOG_SAVE_FILE = "main_log.log"
GRIPPER_OPEN: float = 0.107
GRIPPER_CLOSE: float = 0
PLACE_Z_OFFSET = 0.2  # How far above (in meters) we place our target object on the place loc top bounding box

GRASP_SAMPLES = 500  # Increase to get more (potentially better) antipodal grasp samples. 1000 samples isn't too bad for performance.
GRASP_IRIS_REGION_EPSILON = 0.001  # value used when generating IRIS regions for our grasp when picking object. Lower is more likely to be correct, but will take longer.

PICK_IRIS_REGIONS_SAVE_PATH = Path("./media/iris_regions_to_grasp.yaml")
USE_IRIS_CACHE_ON_FIRST_ITER = True  # Uses the IRIS cache from other runs to speed up the first command of this one.

PICK_VELOCITY_LIMIT_FACTOR = 0.4  # What proportion of the robot's total speed we're allowed to go when picking up our object
# 0.2 is safer, but you can get away with .4 if you're trying to go quicker.
PLACE_VELOCITY_LIMIT_FACTOR = 0.4  # What proportion of the robot's total speed we're allowed to go when placing our object

#########

##### SETUP ######
os.makedirs(DEBUG_SAVE_DIR, exist_ok=True)

# For Mac, add our homebrew folder to the PATH (needed for pydot render diagrams)
current_path = os.environ["PATH"]
os.environ["PATH"] = "/opt/homebrew/bin:" + current_path

# Logging Setup - Log to both console and a log file.
logger = logging.getLogger(__name__)
logging.basicConfig(
    filename=DEBUG_SAVE_DIR / LOG_SAVE_FILE,
    format="%(asctime)s [%(name)s: %(levelname)s] %(message)s (Line %(lineno)d)",
    datefmt="%m/%d/%Y %I:%M:%S %p",
    encoding="utf-8",
    filemode="w",
    level=logging.DEBUG,
)
logger.setLevel(logging.DEBUG)

stream_handler = logging.StreamHandler(sys.stdout)
consoleLogFormatter = logging.Formatter(
    "[%(name)s:%(lineno)d] [%(levelname)s] %(message)s",
    datefmt="%I:%M:%S %p",
)
stream_handler.setFormatter(consoleLogFormatter)
stream_handler.setLevel(logging.INFO)  # What level do we want to see?
logging.getLogger().addHandler(stream_handler)

# Remove noisy log messages from other packages that log directly to the root logger.
root_log_filter: Callable[[logging.LogRecord], bool] = lambda x: x.name != "root"
# Remove GLTF warnings when creating new plants in Drake. (Technically also removes other warnings)
drake_gltf_warning_filter: Callable[[logging.LogRecord], bool] = lambda log: not (
    log.name == "drake" and log.levelno == logging.WARNING
)
stream_handler.addFilter(root_log_filter)
stream_handler.addFilter(drake_gltf_warning_filter)

# Silence other noisy log sources outright
logs_to_silence = [
    "matplotlib",
    "urllib3",
]
for log_name in logs_to_silence:
    log_instance = logging.getLogger(log_name)
    log_instance.setLevel(logging.WARNING)

##############################################################################
#                                  START SCRIPT                              #
##############################################################################

logger.info("Initializing Script")

pick_place_commands: list[PickPlaceCommandType] = [
    ("light blue letter.", "white box bin."),
    ("mustard bottle on table.", "white box bin."),
    # ("mustard bottle.", "white box bin."), # Requires "base" grounding model
    # ("blue can.", "white box bin."),
]

logger.info("Commands: %s", pick_place_commands)


# Start meshcat for visualization
meshcat = StartMeshcat()
assert isinstance(meshcat, Meshcat)

logger.debug("Click the link above to open Meshcat in your browser!")


# Create media folder
if not os.path.exists("./media"):
    logger.debug("Creating Media Directory")
    os.mkdir("./media")


# ### Creating Living Room and Publishing Context
main_scene = create_main_scene(meshcat)

# Set up Perception Model
grounded_sam_context = setup_grounded_sam()

target_obj_text_prompt, place_text_prompt = pick_place_commands[0]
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
    DEBUG,
    DEBUG_SAVE_DIR / "camera_rgb_image_plot.png",
)


reset_plant_to_q_nominal(main_scene)

# Evaluate Perception Model on Images
logger.info(
    "Running Perception Model to find Target Object (%s):", target_obj_text_prompt
)

pick_obj_grounded_sam_results = run_grounded_model_for_each_image(
    grounded_sam_context=grounded_sam_context,
    images=camera_images,
    text_prompt=target_obj_text_prompt,
)

plot_grounded_sam_results(
    cameras,
    camera_images,
    pick_obj_grounded_sam_results,
    DEBUG_SAVE_DIR / "grounded_sam_result_plot_pick_obj.png",
)

# Masking out Point Clouds


cam_point_clouds_pick_obj: dict[str, PointCloud] = (
    convert_grounded_SAM_output_to_masked_pcs(
        cameras, pick_obj_grounded_sam_results, main_scene.station, main_scene.context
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
    Q_INITIAL,
    welded_scene.plant_context,
    GRASP_SAMPLES,
    seed=10,
    plot_output=False,
)

display_grasp_candidate(meshcat, X_WGsampled, q_grasp, main_scene)

# Run Perception Model to find Place location
# Reset robot configuration
reset_plant_to_q_nominal(main_scene)

logger.info("Running Perception Model to find Place location (%s)", place_text_prompt)

place_loc_grounded_sam_results = run_grounded_model_for_each_image(
    grounded_sam_context=grounded_sam_context,
    images=camera_images,
    text_prompt=place_text_prompt,
)

plot_grounded_sam_results(
    cameras,
    camera_images,
    place_loc_grounded_sam_results,
    DEBUG_SAVE_DIR / "grounded_sam_result_plot_place_loc.png",
)

cam_point_clouds_place: dict[str, PointCloud] = (
    convert_grounded_SAM_output_to_masked_pcs(
        cameras, place_loc_grounded_sam_results, main_scene.station, main_scene.context
    )
)

logger.debug("Place Location Point Clouds:", cam_point_clouds_place)

place_loc_pc = get_place_loc_point_cloud(cam_point_clouds_place)
visualize_place_point_clouds(meshcat, cam_point_clouds_place, place_loc_pc)

place_loc_bounding_box = get_bbox_from_drake_pc(place_loc_pc)
full_goal_pos_place = get_place_goal_pos(place_loc_bounding_box, PLACE_Z_OFFSET)

visualize_place_location(meshcat, full_goal_pos_place)
visualize_place_bbox(meshcat, place_loc_bounding_box)

if DEBUG:
    # Quickly save meshcat output with iiwa in grasp configuration
    SetStationConfiguration(
        q_grasp, GRIPPER_OPEN, main_scene.plant_context, main_scene.plant
    )
    main_scene.diagram.ForcedPublish(main_scene.context)

    html_save_dir = DEBUG_SAVE_DIR / "perception_results_meshcat.html"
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
using_home_cache = USE_IRIS_CACHE_ON_FIRST_ITER and True
pick_iris_regions = generate_start_to_pick_iris_regions(
    Q_INITIAL,
    q_grasp,
    q_prepick,
    welded_scene.diagram,
    welded_scene.context,
    welded_scene.plant,
    pick_scene_collision_checker,
    meshcat,
    generate_home_region=(not using_home_cache),
    grasp_region_epsilon=GRASP_IRIS_REGION_EPSILON,
)

if using_home_cache:
    pick_iris_regions_cache = LoadIrisRegionsYamlFile(PICK_IRIS_REGIONS_SAVE_PATH)
    # Reuse the home region from our cache.
    pick_iris_regions["home_region"] = pick_iris_regions_cache["home_region"]

# Save Cache
SaveIrisRegionsYamlFile(PICK_IRIS_REGIONS_SAVE_PATH, pick_iris_regions)


q_pick_traj = gcs_trajopt_from_start_to_goal(
    welded_scene.plant,
    pick_iris_regions["home_region"],
    pick_iris_regions["prepick_region"],
    pick_iris_regions["grasp_region"],
    Q_INITIAL,
    q_grasp,
    debug=True,
    debug_station_and_root_context=(welded_scene.station, welded_scene.context),
    velocity_limit_factor=PICK_VELOCITY_LIMIT_FACTOR,
)
wsg_pick_traj = create_wsg_companion_traj(q_pick_traj, GRIPPER_OPEN)

# TODO: Use planned prepick trajectory? Doesn't seem useful since it's so basic it can be done naively but idk
# q_pick_to_prepick_traj = gcs_trajopt_from_start_to_goal(plant_welded, iris_regions["grasp_region"], iris_regions["home_region"], iris_regions["prepick_region"],
#                                q_grasp, q_prepick, debug=True, debug_station_and_root_context=(station_welded, context_welded))


# Simulate Motion
# Make a new plant
if DEBUG:
    logger.info("Simulating Start to Grasp Trajectory")
    builder_sim, station_sim, sim_context = sim_trajectories(
        q_pick_traj, wsg_pick_traj, meshcat
    )
    html_save_dir = DEBUG_SAVE_DIR / "start_to_grasp_meshcat.html"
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
q_goal = find_q_goal(q_prepick, full_goal_pos_place, convex_hull_welded_gripper_scene)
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
    Q_INITIAL,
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
    velocity_limit_factor=PLACE_VELOCITY_LIMIT_FACTOR,
)
wsg_place_traj = create_wsg_companion_traj(q_place_traj, GRIPPER_CLOSE)


# current_sim_positions = plant_sim.GetPositions(plant_sim_context)


# # Putting Everything together and Final Sim


full_q_traj, full_wsg_traj = make_full_traj(
    Q_INITIAL,
    q_grasp,
    q_prepick,
    q_goal,
    q_pick_traj,
    wsg_pick_traj,
    q_place_traj,
    wsg_place_traj,
    GRIPPER_OPEN,
    GRIPPER_CLOSE,
)

# Final Simulation

logger.info("Simulating Start -> Pick -> Place Trajectory")
builder_sim, station_sim, sim_context = sim_trajectories(
    full_q_traj, full_wsg_traj, meshcat
)
save_meshcat_html(meshcat, DEBUG_SAVE_DIR / "full_pick_to_place_sim_meshcat.html")

suspend_meshcat(meshcat)
