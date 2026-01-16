import matplotlib.pyplot as plt
from PIL import Image
from pydrake.all import (
    CollisionChecker,
    DiagramBuilder,
    ImageRgba8U,
    MeshcatAnimation,
    RobotDiagram,
    PointCloud,
    RigidTransform,
    CameraInfo,
    ImageDepth32F,
    Context,
    MultibodyPlant,
    Meshcat,
    Parser,
    QuaternionFloatingJoint,
    ModelInstanceIndex,
    WeldJoint,
    RigidBodyFrame,
    RigidBody,
    HPolyhedron,
    Rgba,
    RollPitchYaw,
    MemoryFile,
    InMemoryMesh,
    Mesh,
)

from manipulation.station import (
    LoadScenario,
    MakeHardwareStation,
    AddPointClouds,
)

from manipulation.create_sdf_from_mesh import create_sdf_from_mesh
from matplotlib import pyplot as plt

from pathlib import Path

from manipulation.scenarios import AddWsg

import numpy as np
import trimesh
import os
import re

from typing import Literal, TypeVar, Callable


# Implement logging
import logging

from defs import ConstantsConfigInfo, GlobalConstants, PickPlaceCommandType, SceneInfo

logger = logging.getLogger(__name__)

def random_RGBA(seed: int | None = None) -> Rgba:
    """
    Uses trimesh to produce a random RGBA color.
    """
    if seed is not None:
        np.random.seed(seed)
    return Rgba(
        *trimesh.visual.color.to_float(trimesh.visual.random_color()).tolist() # pyright: ignore[reportAttributeAccessIssue]
    )


def plot_n_by_3_mat(points, newfig=True, num=1, marker="o", **plt_kwargs):
    if newfig:
        fig = (
            plt.figure()
        )  # prevents realloc and memory leaks: https://stackoverflow.com/a/65910539/20791863
        ax = fig.add_subplot(projection="3d")

    else:
        ax = plt.gca()

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], marker=marker, **plt_kwargs)
    plt.xlabel("X")
    ax.xaxis.set_inverted(True)  # Matches meshcat view better
    plt.ylabel("Y")
    ax.yaxis.set_inverted(True)  # Matches meshcat view better
    ax.set_zlabel("Z") # pyright: ignore[reportAttributeAccessIssue]


def get_global_iiwa_q_nominal() -> list[float]:
    """
    Nominal q joint configuration for the iiwa.

    :return: Joint configuration for iiwa in its starting (nominal) configuration, as would be input into a `plant.SetPositions` function.
    :rtype: list[float]
    """
    return GlobalConstants().iiwa_q_initial


def scale_trimesh_from_center(mesh: trimesh.Trimesh, scale: float):
    center_of_mass = mesh.center_mass

    # Put center of mass at the origin, scale from the center, then put it back.
    mesh.apply_translation(-center_of_mass)
    mesh.apply_scale(scale)
    mesh.apply_translation(center_of_mass)

    return mesh


def get_gripper_frame_from_plant(
    plant: MultibodyPlant, gripper_name="gripper"
) -> RigidBodyFrame:
    gripper_instance = plant.GetModelInstanceByName(gripper_name)
    body_frame = plant.GetFrameByName("body", gripper_instance)

    # We're looking for the actual RigidBodyFrame on the Gripper
    assert body_frame.is_body_frame()
    assert isinstance(body_frame, RigidBodyFrame)

    return body_frame


def create_convex_hull_sdf(
    convex_hull_non_centered: trimesh.Trimesh,
    plant: MultibodyPlant,
    plant_context: Context,
    mesh_padding_scale=1.2,
    save_path="./assets/centered_model_convex_hull.obj",
) -> Path:
    """
    Create an SDF of a convex hull model with coordinates that allow it
    to be perfectly transformed back into place when welded to the gripper.

    :param convex_hull_non_centered: Description
    :type convex_hull_non_centered: trimesh.Trimesh
    :param plant: Any plant that has a gripper.
                  Include a context for the gripper to be at the desired location.
    :type plant: save_path
    :return: Description
    :rtype: Path
    """
    model_convex_hull_centered = convex_hull_non_centered.copy()

    # Invert the current gripper transform and save it out to the SDF so that everything is correct when we load it
    X_WGcurrent = get_gripper_frame_from_plant(plant).CalcPoseInWorld(plant_context)
    X_GW = X_WGcurrent.inverse()

    model_convex_hull_centered.apply_transform(X_GW.GetAsMatrix4())

    # Scale mesh from center
    scale_trimesh_from_center(model_convex_hull_centered, mesh_padding_scale)

    # Save model
    centered_obj_file_info = trimesh.exchange.obj.export_obj(  # type: ignore
        model_convex_hull_centered, include_normals=True
    )
    with open(save_path, "w") as file:
        file.write(centered_obj_file_info)

    centered_convex_hull_path = Path(save_path)

    # Generate SDF file
    create_sdf_from_mesh(
        centered_convex_hull_path,
        1.0,  # Mass
        1.0,  # scale (don't change)
        False,  # Hydroelastic compliant
        1.0,  # Hydroelastic modulus
        None,  # Dissaption -> Friction coeffs
        None,
        None,
        False,  # preview with trimesh
    )

    centered_convex_sdf_path = centered_convex_hull_path.parent / (
        centered_convex_hull_path.stem + ".sdf"
    )

    return centered_convex_sdf_path


# REALLY need to make sure that I get this implementation right as
# it underlies everything else I do. Basically copying from Drake ngl.
def convert_depth_img_to_pc(camera_info: CameraInfo, X_WC: RigidTransform, depth_image: ImageDepth32F, mask: np.ndarray):
    """
    Convert a depth image and camera info into a point cloud, along with an associated mask.
    In the mask, 1s mean a point is kept and 0 means it's thrown away.
    Referenced from https://github.com/RobotLocomotion/drake/blob/master/perception/depth_image_to_point_cloud.cc.

    Mask should be (w, h)

    **NOTE**: This function also automatically removes points with *invalid depths*, meaning no NaN or inf point values will exist.
    """

    height = depth_image.height()
    width = depth_image.width()

    cx = camera_info.center_x()
    cy = camera_info.center_y()

    fx_inv = 1 / camera_info.focal_x()
    fy_inv = 1 / camera_info.focal_y()

    scale = 1 # Copying over drake functionality, not exposed tho

    # TODO: Use this constants to prevent bad depth estimations?
    # Can "auto-mask" these values from depth with a logical array and or it to make things easier
    kTooClose = 0
    kTooFar = np.inf

    depths = depth_image.data.ravel() # pyright: ignore[reportAttributeAccessIssue]

    # Create mask for valid depth values (not too close or far)
    valid_depth_mask = ~((depths == kTooClose) | (depths == kTooFar))

    # Efficient computation of (u - cx) and (vx - cy) terms to prevent slow python looping
    # NOTE: Could also be done with the intrinsic matrix but idk
    u_factors = np.arange(width) # x values
    v_factors = np.arange(height) # y values

    all_u, all_v = np.meshgrid(u_factors, v_factors) # (h, w)

    all_u = all_u.ravel()
    all_v = all_v.ravel() # (w x h, )

    # Mask out the u-v (xy) values.
    uv_mask = mask[all_v, all_u].astype('bool') # (w x h, ) 

    # Combine masks to remove all invalid values
    full_mask = valid_depth_mask & uv_mask

    u_masked = all_u[full_mask] # (masked(w x h), )
    v_masked = all_v[full_mask]

    u_cx = u_masked - cx # (masked(w x h), )
    v_cy = v_masked - cy

    # Use the same masks for depths
    masked_depths = depths[full_mask]

    camera_space_coords_x = (scale * masked_depths * u_cx * fx_inv)
    camera_space_coords_y = scale * masked_depths * v_cy * fy_inv
    camera_space_coords_z = (scale * masked_depths)

    camera_space_coords = np.vstack((camera_space_coords_x, camera_space_coords_y, camera_space_coords_z)) # (3, n)

    output = PointCloud(new_size=camera_space_coords.shape[1])
    output.mutable_xyzs()[:] = X_WC @ camera_space_coords

    return output


def convert_drake_pc_to_trimesh_pc(drake_pc: PointCloud) -> trimesh.PointCloud:
    """
    Only transfers vertex data, no colors.
    """
    trimesh_pc = trimesh.PointCloud(drake_pc.mutable_xyzs().T)
    return trimesh_pc


def convert_trimesh_pc_to_drake_pc(trimesh_pc: trimesh.PointCloud) -> PointCloud:
    """
    Only transfers vertex data, no colors.
    """
    drake_pc = PointCloud(new_size=trimesh_pc.shape[0])
    drake_pc.mutable_xyzs()[:] = trimesh_pc.vertices.T
    return drake_pc


def convert_trimesh_to_memory_file(
    mesh: trimesh.Trimesh, name="converted_trimesh"
) -> MemoryFile:
    obj_file_contents = trimesh.exchange.obj.export_obj(mesh, include_normals=True)  # type: ignore
    assert isinstance(obj_file_contents, str)
    return MemoryFile(obj_file_contents, ".obj", name)


def convert_trimesh_to_drake_mesh(
    mesh: trimesh.Trimesh, name="converted_trimesh"
) -> Mesh:
    mesh_data = InMemoryMesh(mesh_file=convert_trimesh_to_memory_file(mesh, name))
    return Mesh(mesh_data)


def SetStationConfiguration(
    q_iiwa: np.ndarray | list[float],
    gripper_setpoint: float,
    context_plant: Context,
    plant: MultibodyPlant,
) -> None:
    """
    :param q_iiwa: (7,) tuple, joint angle of robots in radian.
    :param gripper_setpoint: float, gripper opening distance in meters.

    Does not force publish diagram context.
    :return:
    """
    plant.SetPositions(
        context_plant,
        plant.GetModelInstanceByName("iiwa"),
        q_iiwa, # pyright: ignore[reportArgumentType]
    )
    plant.SetPositions(
        context_plant,
        plant.GetModelInstanceByName("gripper"),
        [-gripper_setpoint / 2, gripper_setpoint / 2], # pyright: ignore[reportArgumentType]
    )
    logger.debug("Set iiwa positions to %s", q_iiwa)
    logger.debug("Set gripper position to %s", gripper_setpoint)


def create_living_room_scene(
    meshcat: Meshcat | None = None,
    parser_prefinalize_callback=None,
    add_point_clouds: bool = True,
    weld_gripper: bool = False,
    copy_state_from_plant_and_context: tuple[MultibodyPlant, Context] | None = None,
    convex_hull_sdf: Path | None = None,
    convert_to_absolute_paths=True,
) -> tuple[DiagramBuilder, RobotDiagram]:
    """
    Living Room Scene with Point Clouds, meshcat, and outputs.

    Can optionally copy over the state from an existing plant and its context
    in order to work from a non-beginning position.

    convex_hull_sdf lets you specify a path to an sdf asset that contains the pick_model convex hull.
    """
    # Find scenario name from our globals.
    scenario_filename = GlobalConstants().scenario_filename

    with open(scenario_filename, "r") as f:
        scenario_data = f.read()
        if convert_to_absolute_paths:
            scenario_data = convert_yaml_file_paths(scenario_data, "absolute")
        # If we're not welding the gripper, add a schunk wsg controller to our scenario data.
        # TODO: Hacky solution
        if not weld_gripper:
            scenario_data += "\n    gripper: !SchunkWsgDriver {}"

    # Read our initial schenario (still minus gripper body)
    scenario = LoadScenario(data=scenario_data)

    # Change what type of gripper we add based on whether or not it's welded.
    def _prefinalize_callback(parser: Parser):
        iiwa_model_instance = parser.plant().GetModelInstanceByName("iiwa")
        gripper_model_instance = AddWsg(
            parser.plant(), iiwa_model_instance, welded=weld_gripper, sphere=False
        )

        # Call our passed in callback
        if parser_prefinalize_callback:
            parser_prefinalize_callback(parser)

        # Copy objects callback
        if copy_state_from_plant_and_context is not None:
            copy_object_positions_from_plant(
                *copy_state_from_plant_and_context, parser.plant()
            )

        # Add Convex Hull
        if convex_hull_sdf is not None:
            convex_hull_model = parser.AddModels(convex_hull_sdf)
            convex_hull_model = convex_hull_model[0]  # Only one model in SDF

            parser_plant: MultibodyPlant = parser.plant()

            # Get the single link / frame in there and weld it to the gripper
            convex_hull_frame_ids = parser_plant.GetFrameIndices(convex_hull_model)
            convex_hull_main_frame = parser_plant.get_frame(convex_hull_frame_ids[0])

            gripper_frame_ids = parser_plant.GetFrameIndices(gripper_model_instance)
            gripper_main_frame = parser_plant.get_frame(gripper_frame_ids[0])

            parser_plant.WeldFrames(
                gripper_main_frame,
                convex_hull_main_frame,
                RigidTransform(),
            )

            # Exclude collisions between the gripper body and convex hull
            # (Enables better IRIS region checking and IK)
            collision_filter_groups = parser.GetCollisionFilterGroups()

            gripper_body: RigidBody = gripper_main_frame.body()
            convex_hull_body: RigidBody = convex_hull_main_frame.body()

            collision_filter_groups.AddExclusionPair(
                (
                    gripper_body.scoped_name().to_string(),
                    convex_hull_body.scoped_name().to_string(),
                ) # pyright: ignore[reportArgumentType]
            )

    def _prebuild_callback():
        pass

    station = MakeHardwareStation(
        scenario,
        meshcat=meshcat,
        parser_prefinalize_callback=_prefinalize_callback,
    )
    builder = DiagramBuilder()
    builder.AddSystem(station)

    if add_point_clouds:
        # Add point clouds to the diagram and expose them as outputs
        to_point_cloud = AddPointClouds(
            scenario=scenario, station=station, builder=builder, meshcat=meshcat
        )

        for camera_name in to_point_cloud:
            builder.ExportOutput(
                to_point_cloud[camera_name].get_output_port(),
                f"{camera_name}_point_cloud",
            )

    assert isinstance(station, RobotDiagram)
    return builder, station


def create_welded_living_room_scene(
    meshcat: Meshcat | None = None,
    copy_state_from_plant_and_context: tuple[MultibodyPlant, Context] | None = None,
    convex_hull_sdf: Path | None = None,
) -> tuple[DiagramBuilder, RobotDiagram]:
    def _parser_callback(parser: Parser):
        plant: MultibodyPlant = parser.plant()
        weld_all_free_objects_to_world(plant)

    return create_living_room_scene(
        meshcat=meshcat,
        parser_prefinalize_callback=_parser_callback,
        add_point_clouds=False,
        weld_gripper=True,
        copy_state_from_plant_and_context=copy_state_from_plant_and_context,
        convex_hull_sdf=convex_hull_sdf,
    )


def get_all_poses_from_objects(
    plant: MultibodyPlant, plant_context: Context, objects_to_retrieve: list[str]
) -> list[RigidTransform]:
    poses = []

    for obj_name in objects_to_retrieve:
        model_instance = plant.GetModelInstanceByName(obj_name)
        frame_indices = plant.GetFrameIndices(model_instance)

        # Weld every link frame inside the model to the world
        for frame_index in frame_indices:
            link_frame = plant.get_frame(frame_index)
            print(link_frame.name)
            print(link_frame.is_body_frame())
            X_WFrame = link_frame.CalcPoseInWorld(plant_context)
            poses.append(X_WFrame)

    return poses

def weld_selected_objects_to_world(
    plant: MultibodyPlant, objects_to_weld: list[str]
) -> None:
    """
    Welds all objects in objects_to_weld to the world frame in the same position that they're currently in.

    Each object in `objects_to_weld` is a model name.
    """
    for obj_name in objects_to_weld:
        model_instance = plant.GetModelInstanceByName(obj_name)
        frame_indices = plant.GetFrameIndices(model_instance)

        # Remove all its normal joints, replacing them with welded joints:
        for joint_index in plant.GetJointIndices(model_instance):
            joint = plant.get_joint(joint_index)

            # Create a new weld joint with the original joint's parent, child, and default pose.
            parent_frame = joint.frame_on_parent()
            child_frame = joint.frame_on_child()
            joint_default_pose = joint.GetDefaultPose()

            # Remove original joint before adding the weld
            plant.RemoveJoint(joint)

            plant.WeldFrames(parent_frame, child_frame, joint_default_pose)

def weld_all_free_objects_to_world(plant: MultibodyPlant) -> None:
    """
    Welds all quaternion_floating_joints (replaceas them with weld_joints).
    """
    # Remove all QuaternionFloatingJoints and replcae them with welded_joints.
    for joint_index in plant.GetJointIndices():
        joint = plant.get_joint(joint_index)

        if joint.type_name() == QuaternionFloatingJoint.kTypeName:
            # Create a new weld joint with the original joint's parent, child, and default pose.
            parent_frame = joint.frame_on_parent()
            child_frame = joint.frame_on_child()
            joint_default_pose = joint.GetDefaultPose()

            # Remove original joint before adding the weld
            plant.RemoveJoint(joint)

            plant.WeldFrames(parent_frame, child_frame, joint_default_pose)


def copy_object_positions_from_plant(
    teacher_plant: MultibodyPlant,
    teacher_plant_context: Context,
    child_plant: MultibodyPlant,
):
    # From Drake documentation for multibody plant:
    # Indices 0 and 1 are reserved for the world and stuff without an index. We're not focusing on those.
    start_index = 2

    # Object positions we're not going to copy (iiwa can be done w/ context objects,
    #  gripper can be welded or not between plants and doesn't make sense to copy)
    objects_to_ignore = set(["iiwa", "gripper"])

    for model_instance in range(start_index, child_plant.num_model_instances()):
        child_model_instance = ModelInstanceIndex(model_instance)

        # Don't copy over objects we're ignoring.
        model_name = child_plant.GetModelInstanceName(child_model_instance)
        if model_name in objects_to_ignore:
            continue

        # Look up joints belonging to child
        child_model_joints = child_plant.GetJointIndices(child_model_instance)
        for joint_idx in child_model_joints:
            child_joint_instance = child_plant.get_joint(joint_idx)

            # Only handle weld joints (others can be handled w/ a context obj)
            if child_joint_instance.type_name() == WeldJoint.kTypeName:
                # Calc relative transform between the two bodies involved in the teacher plant
                # and replace the weld with a new one based on that.

                # Get joint info for looking up in teacher plant
                parent_frame = child_joint_instance.frame_on_parent()
                child_frame = child_joint_instance.frame_on_child()

                parent_model = child_joint_instance.parent_body().model_instance()
                child_model = child_joint_instance.child_body().model_instance()

                parent_model_name = child_plant.GetModelInstanceName(parent_model)
                child_model_name = child_plant.GetModelInstanceName(child_model)

                if teacher_plant.HasModelInstanceNamed(
                    parent_model_name
                ) and teacher_plant.HasModelInstanceNamed(child_model_name):
                    # Look up these same frames in the other plant
                    parent_model_teacher = teacher_plant.GetModelInstanceByName(
                        parent_model_name
                    )
                    child_model_teacher = teacher_plant.GetModelInstanceByName(
                        child_model_name
                    )

                    parent_frame_teacher = teacher_plant.GetFrameByName(
                        parent_frame.name(), parent_model_teacher
                    )
                    child_frame_teacher = teacher_plant.GetFrameByName(
                        child_frame.name(), child_model_teacher
                    )

                    # Get ground truth info about pose
                    X_PC_teacher = teacher_plant.CalcRelativeTransform(
                        teacher_plant_context, parent_frame_teacher, child_frame_teacher
                    )

                    # Use this truth to create a new weld.
                    # Remove the old joint, add the new one
                    child_plant.RemoveJoint(child_joint_instance)
                    child_plant.WeldFrames(parent_frame, child_frame, X_PC_teacher)


def get_iiwa_model_instance_index(plant: MultibodyPlant) -> ModelInstanceIndex:
    return plant.GetModelInstanceByName("iiwa")


def get_convex_hull_model_index(plant: MultibodyPlant) -> ModelInstanceIndex:
    """
    Only useful for specially welded plants that have a convex hull model welded to the robot gripper.
    """
    return plant.GetModelInstanceByName("centered_model_convex_hull")


def calc_ellipsoid_volume(region: HPolyhedron) -> float:
    return region.MaximumVolumeInscribedEllipsoid().CalcVolume()


def get_all_camera_images(
    station: RobotDiagram,
    station_context: Context,
    cameras: list[str],
    debug: bool,
    debug_save_path: Path,
) -> list[Image.Image]:
    camera_images = []

    fig, axes = plt.subplots(
        1, len(cameras), figsize=(5 * len(cameras), 4), constrained_layout=True
    )

    for ax, cam in zip(axes, cameras):
        img = station.GetOutputPort(f"{cam}.rgb_image").Eval(station_context)
        # Type checking
        assert isinstance(img, ImageRgba8U)

        arr = np.array(img.data, copy=False).reshape(img.height(), img.width(), -1)

        # Plot Image
        im = ax.imshow(arr)
        ax.set_title(f"{cam} rgb image")
        ax.axis("off")

        # Save Image
        pil_image = Image.fromarray(arr)
        camera_images.append(
            pil_image.convert("RGB")
        )  # Properly format things to prevent them from breaking later

        if debug:
            img_name = debug_save_path.parent / f"{cam}_rgb_image.png"
            pil_image.save(img_name)
            logger.debug(f"Saved image to {img_name}.")

    if debug:
        # Save plot out
        plt.savefig(debug_save_path)
        logger.debug(f"Saved plot to {debug_save_path}.")
    return camera_images


def save_meshcat_html(meshcat: Meshcat, save_loc: os.PathLike):
    with open(save_loc, "w") as f:
        f.write(meshcat.StaticHtml())


def suspend_meshcat(
    meshcat: Meshcat,
    button_name="Quit",
    meshcat_function: Callable[[Meshcat], None] | None = None,
):
    """
    Pause execution of program to wait for user input on meshcat.
    """
    print(f"Press the '{button_name}' button in Meshcat to continue.")
    meshcat.AddButton(button_name, "Escape")

    while meshcat.GetButtonClicks(button_name) < 1:
        if meshcat_function is not None:
            meshcat_function(meshcat)
        pass

    meshcat.DeleteButton(button_name)


def clear_meshcat_anim(meshcat: Meshcat) -> None:
    # TODO: Both empty for some reason, seems that Drake can't.
    logger.debug("Sliders: %s", meshcat.GetSliderNames())
    logger.debug("Buttons: %s", meshcat.GetButtonNames())

    # TODO: No idea how to remove the actual "animation" popup button.
    # Can't set an animation GUI to be empty and the actual documentation doesn't seem to have an idea either?
    # (Source:  https://drake.mit.edu/doxygen_cxx/classdrake_1_1geometry_1_1_meshcat.html#aa4272f092573240b5824fbc8caa049ce)
    logger.debug("Clearing Meshcat Animation")
    meshcat.DeleteRecording()
    meshcat.DeleteAddedControls()
    empty_animation = MeshcatAnimation()
    meshcat.SetAnimation(empty_animation)


def get_file_safe_command_string(command: PickPlaceCommandType):
    pick_string = str(command[0]).strip().strip(".").replace(" ", "_")
    place_string = str(command[1]).strip().strip(".").replace(" ", "_")

    return f"pick_{pick_string}_place_{place_string}"


def convert_yaml_file_paths(
    yaml_data: str, convert_to: Literal["relative", "absolute"] = "absolute"
):
    """
    Any file specified using a "file://" URI is picked up and converted to either its absolute or relative representation.
    Relative paths are deteremined from the current working directory (/src/).
    """
    logger.debug(f"Converting yaml data to {convert_to} paths.")
    # Regex Debug: https://regex101.com/r/3OyZtt/1
    find_file_URIs_regex = r"file://([/\.\w -]+)"
    matches = re.finditer(find_file_URIs_regex, yaml_data, re.MULTILINE)
    split_yaml = re.split(find_file_URIs_regex, yaml_data)

    for matchNum, match in enumerate(matches, start=1):
        logger.debug(
            "Match {matchNum} was found at {start}-{end}: {match}".format(
                matchNum=matchNum,
                start=match.start(),
                end=match.end(),
                match=match.group(),
            )
        )
        groupNum = match.lastindex  # 1 capturing group in the regex
        assert groupNum is not None

        parsed_path = match.group(groupNum)
        logger.debug(
            "Group {groupNum} found at {start}-{end}: {group}".format(
                groupNum=groupNum,
                start=match.start(groupNum),
                end=match.end(groupNum),
                group=parsed_path,
            )
        )

        uri_path = Path(parsed_path)
        if not uri_path.is_absolute():
            uri_path = Path.cwd() / uri_path

        logger.debug(f"Path URI evaluates to {uri_path.absolute()}")

        if convert_to == "absolute":
            converted_path = uri_path.absolute()
        elif convert_to == "relative":
            converted_path = uri_path.relative_to(Path.cwd())
        else:
            raise (ValueError("Invalid Conversion Type"))

        # We know the index of this match in the split array because of it's structure:
        # [pre_match1, match1, pre_match2, match2, ...]
        split_arr_index = matchNum * 2 - groupNum
        logger.debug(
            f'Replacing "{split_yaml[split_arr_index]}" with "{converted_path}"'
        )

        # Replace file text in yaml with converted Path.
        split_yaml[split_arr_index] = "file://" + str(converted_path)

    return "".join(split_yaml)


T = TypeVar("T")
def get_dict_value(config: dict, key: str, default: T) -> T:
    """
    Runtime type checking for dictionary retrieval with a default value.
    """
    val = config.get(key, default)
    assert isinstance(val, type(default))

    return val


def pretty_print_rpy(rpy: RollPitchYaw):
    deg2rad = lambda rad: f"{np.rad2deg(rad):.4f}"
    return f"Roll Pitch Yaw (deg): [{deg2rad(rpy.roll_angle())}, {deg2rad(rpy.pitch_angle())}, {deg2rad(rpy.yaw_angle())}]"


def pretty_print_transform(transform: RigidTransform) -> str:
    return f"""
    Rotation: {pretty_print_rpy(transform.rotation().ToRollPitchYaw())}
    Position: {transform.translation().tolist()}"""


def report_on_query_objects(scene: SceneInfo, query_objects: list[str]):
    logger.info("Reporting on query objects %s", query_objects)
    for obj_name in query_objects:
        logger.info("Object %s", obj_name)
        model_index = scene.plant.GetModelInstanceByName(obj_name)

        positions = scene.plant.GetPositions(scene.plant_context, model_index)
        logger.info(f"q_obj: {positions}")

        frame_indices = scene.plant.GetFrameIndices(model_index)
        for frame_idx in frame_indices:
            frame = scene.plant.get_frame(frame_idx)
            if frame.is_body_frame():
                logger.info(f'Frame "{frame.scoped_name()}":')
                X_WFrame = frame.CalcPoseInWorld(scene.plant_context)
                logger.info(f"World Transform: {pretty_print_transform(X_WFrame)}")
        logger.info(f"----------")


def print_meshcat_camera_position(meshcat: Meshcat):
    """
    Gets (and prints) the current camera pose.
    Requires that meshcat was called with track_camera query parameter
    (e.g. http://localhost:7000/?tracked_camera=on)
    """
    meshcat_cam_transform = meshcat.GetTrackedCameraPose()
    if meshcat_cam_transform is not None:
        logger.info(
            "Meshcat Camera Transform:%s", pretty_print_transform(meshcat_cam_transform)
        )
        logger.info("============")


def create_position_sliders_for_query_objects(
    meshcat: Meshcat, config: ConstantsConfigInfo
) -> Callable[[Meshcat], None]:
    meshcat.AddSlider("dx", -1, 1, 0.01, 0)
    meshcat.AddSlider("dy", -1, 1, 0.01, 0)
    meshcat.AddSlider("dz", -1, 1, 0.01, 0)

    def _update_query_objs(query_objs: list[str]):
        def _update_meshcat(meshcat_viz: Meshcat):
            dx, dy, dz = (
                meshcat.GetSliderValue("dx"),
                meshcat.GetSliderValue("dy"),
                meshcat.GetSliderValue("dz"),
            )
            X_ParentObj = RigidTransform([dx, dy, dz])  # type: ignore
            for obj_name in query_objs:
                meshcat.SetTransform(f"illustration/{obj_name}", X_ParentObj)

            meshcat.Flush()

        return _update_meshcat

    return _update_query_objs(config.query_objects)


def get_all_camera_names(station: RobotDiagram) -> list[str]:
    """
    Regex match camera names based on station output ports.
    """
    camera_names = set()  # no duplicates
    camera_name_regex = r"(\w+).rgb_image"
    for port_num in range(station.num_output_ports()):
        port_name = station.get_output_port(port_num).get_name()

        # Try and match port name to the regex string and add its capturing group
        matches = re.match(camera_name_regex, port_name)
        if matches is not None:
            groupNum = 1  # 0 always reserved for full match
            camera_names.add(matches.group(groupNum))

    logger.debug(f"Camera Names: {sorted(list(camera_names))}")

    return sorted(list(camera_names))


def ignore_collision_for(
    q_grasp: np.ndarray,
    collision_checker: CollisionChecker,
    model_name: Literal[
        "centered_model_convex_hull", "gripper"
    ] = "centered_model_convex_hull",
    enable_logging: bool = False,
):
    logger.disabled = not enable_logging
    """
    Modifies a collision checker so that it ignores the collision at the specified q configuration.
    """
    # Look for the collision with the robot's initial configuration (small influence distance) and ignore it
    clearance = collision_checker.CalcRobotClearance(q_grasp, 0)
    logger.info(f"Colliding Robot Ids: {clearance.robot_indices()}")
    logger.info(f"Colliding Object Ids: {clearance.other_indices()}")

    assert (
        len(clearance.robot_indices()) == 1
    )  # Only one collision (TODO: Replace with a more comprehensive check that all collisions belong to free-body objects?)
    # The collision should come from the convex hull (not the iiwa body).
    assert (
        collision_checker.model()
        .plant()
        .get_body(clearance.robot_indices()[0])
        .scoped_name()
        .get_namespace()
        == model_name
    )
    # Filter the collision so that we can now plan through that region.
    for robot_id, other_id in zip(clearance.robot_indices(), clearance.other_indices()):
        collision_checker.SetCollisionFilteredBetween(robot_id, other_id, True)

    # We should now be collision-free.
    assert collision_checker.CheckConfigCollisionFree(q_grasp)
    logger.disabled = False
