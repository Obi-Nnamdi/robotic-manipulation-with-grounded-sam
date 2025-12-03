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
)

import numpy as np
import trimesh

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

    depths = depth_image.data.ravel()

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
    camera_space_coords_y = (scale * masked_depths * v_cy * fx_inv)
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


def SetStationConfiguration(
    q_iiwa: tuple,
    gripper_setpoint: float,
    context_plant: Context,
    plant: MultibodyPlant,
) -> None:
    """
    :param q_iiwa: (7,) tuple, joint angle of robots in radian.
    :param gripper_setpoint: float, gripper opening distance in meters.
    :return:
    """
    plant.SetPositions(
        context_plant,
        plant.GetModelInstanceByName("iiwa"),
        q_iiwa,
    )
    plant.SetPositions(
        context_plant,
        plant.GetModelInstanceByName("wsg"),
        [-gripper_setpoint / 2, gripper_setpoint / 2],
    )
