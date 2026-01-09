import logging

import numpy as np
from manipulation.meshcat_utils import AddMeshcatTriad

from helpers import SetStationConfiguration, get_gripper_frame_from_plant, random_RGBA
from scene_setup import SceneInfo

logger = logging.getLogger(__name__)


from pydrake.all import Meshcat, PointCloud, ReadObjToTriangleSurfaceMesh, Rgba, RigidTransform, Sphere
import trimesh
from manipulation import running_as_notebook


from pathlib import Path


def save_convex_hull(
    model_convex_hull: trimesh.Trimesh,
    save_path: str = "./media/model_convex_hull.obj",
) -> Path:
    # Save model (for debugging)
    obj_file_info = trimesh.exchange.obj.export_obj(model_convex_hull)  # type: ignore
    obj_save_path = Path(save_path)
    with open(obj_save_path, "w") as file:
        file.write(obj_file_info)
        logger.debug("Wrote Target Object convex hull to %s", obj_save_path.absolute())
    return obj_save_path


def display_convex_hull_meshcat(meshcat: Meshcat, model_convex_hull: trimesh.Trimesh) -> None:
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
) -> None:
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


def visualize_place_point_clouds(
    meshcat: Meshcat,
    cam_point_clouds_place: dict[str, PointCloud],
    down_sampled_pcd_place: PointCloud,
):
    # visualize the masked point clouds and the concatenated ones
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
