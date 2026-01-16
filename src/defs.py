from pydrake.all import Context, Diagram, DiagramBuilder, MultibodyPlant, RobotDiagram


import typing
import types
from typing import NamedTuple, Tuple, Union, Any, get_args

from dataclasses import dataclass, field, InitVar, fields, Field

from pathlib import Path

import logging

logger = logging.getLogger(__name__)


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


# Structure: (pick command, place command)
PickPlaceCommandType = Tuple[str, str]
Number = Union[float, int]


def validate_commands(command_list: list) -> list[PickPlaceCommandType]:
    pick_place_commands: list[PickPlaceCommandType] = []
    for command in command_list:
        assert len(command) == 2
        assert isinstance(command[0], str)
        assert isinstance(command[1], str)

        pick_place_commands.append(tuple(command))

    return pick_place_commands


def validate_dataclass(obj) -> bool:
    """
    Ensures this dataclass has the correct types based on its specification.
    Supports basic types and unions.
    """
    logger.debug("Validating Object")
    ret = True
    # Based off https://stackoverflow.com/a/50622643
    for field_name, field_def in obj.__dataclass_fields__.items():
        logger.debug(f"{field_name = }, {field_def = }")

        # Unsubscript the type if possible (list[str] -> list), etc.
        actual_type = typing.get_origin(field_def.type) or field_def.type

        # Init-only arguments
        if isinstance(actual_type, InitVar):
            # Get rid of the init_var wrapper and save it for future use.
            initvar_subtype = actual_type.type

            actual_type = typing.get_origin(initvar_subtype) or initvar_subtype

        if isinstance(field_def.type, (types.UnionType)) or actual_type == typing.Union:
            # Handles both unions typed with pipe (|) and type defined unions (Number)
            actual_type = get_args(field_def.type)

        actual_value = getattr(obj, field_name)
        logger.debug(f"{actual_type = }, {actual_value = }")
        if actual_value is not None and not isinstance(actual_value, actual_type):
            logger.error(
                f"\t{field_name}: '{type(actual_value)}' instead of '{field_def.type}'"
            )
            ret = False

        if actual_type == list:
            # TODO: Warning suppressed for now but should honestly be fixed by refactoring function.
            list_types = get_args(field_def.type) or get_args(
                initvar_subtype  # pyright: ignore[reportPossiblyUnboundVariable]
            )
            for sub_val in actual_value:
                if not isinstance(sub_val, list_types):
                    logger.error(
                        f"\t{field_name}: {sub_val} (type {type(sub_val)}) is not one of {list_types}."
                    )
                    ret = False

        if actual_type == dict:
            # TODO: getting the dict args this way only works because of how we're doing InitVar processing,
            # very hacky and this should be a longer recursive function at some point.
            dict_args = get_args(field_def.type) or get_args(
                initvar_subtype  # pyright: ignore[reportPossiblyUnboundVariable]
            )

            # TODO: Handle dict validation (would want to do recurision with type parsing.)
            logger.debug(
                f"Dict validation (args: {get_args(dict_args)}) is not supported."
            )

    return ret


def get_default_val(field: Field) -> Any:
    if callable(field.default_factory):
        return field.default_factory()
    else:
        return field.default


@dataclass(frozen=True)
class ConstantsConfigInfo:
    """
    Information for Configuring our Main Pick-Place Script.

    Attributes:
        scenario_filename: Filepath to the scenario file to be simulated with.
        verbose: Enable more detailed output written to a folder on disk specified by `verbose_output_save_dir`.
          Requires a fair amount of hard drive space (~500 MB for 2 commands) if True. Saves meshcat pages, camera images, logs, etc.
        verbose_output_save_dir: When using a relative path, defined from /src working directory.
        log_save_file: Name of log file generated in `verbose_output_save_dir` when `verbose` is `True`.
        initial_meshcat_debug: If True, the script freezes at the start and prints debug information about Meshcat. Do NOT use with a log file (i.e. verbose=True) unless you want it to be gigantic.
        pause_script_between_commands: If True, the script freezes in between commands and you click a meshcat button to resume.
        flush_meshcat_between_commands: Allow meshcat to "catch up" between commands (good when watching script progress on a browser)
        add_unmasked_point_clouds_to_meshcat: Add full point clouds for all clouds to initial meshcat scene.
        gripper_open: Open joint value for gripper.
        gripper_close: Closed joint value for gripper.
        prepick_time: Time it takes to go from grip -> prepick position (in seconds)
        place_z_offset: How far (in meters) we put our gripper above the identified place location's bounding box.
        grasp_samples: Increase to get more (potentially better) antipodal grasp samples. 1000 samples isn't too bad for performance.
        grasp_prepick_dist: Distance from the grasp position to its prepick pose. Default value is usually fine. Increase if you're trying to pick up a very large object.
        grasp_sample_seed: Seed to use when sampling grasps on pick object.
        grasp_prepick_ik_collision_dist: Distance (meters) used to enforce valid collision-free poses when searching for a prepick configuration from our grasp.
        place_planning_convex_hull_scale: Scale of the target object convex hull used for planning the prepick -> place trajectory. Larger values cause the robot to avoid things with a larger clearance while picking up the target object, but too large would cause it to think it's constantly in collision.
        grasp_iris_region_epsilon: Value used when generating IRIS regions for our grasp when picking object. Lower is more likely to be correct, but will take longer.
        pick_obj_reconciliation_min_neighbors: Filter threshold when pruning outliers from point cloud for the pick object. Increase to remove more points.
        place_loc_reconciliation_min_neighbors: Filter threshold when pruning outliers from point cloud for the place location. Increase to remove more points.
        grasp_iris_region_max_iters: Number of iterations for generating grasp IRIS region.
        pick_home_iris_region_epsilon: epsilon for our initial iiwa configuration IRIS region when picking
        pick_home_iris_region_max_iters: Max number of iterations for generating pick_home region.
        pick_prepick_iris_region_epsilon: epsilon for our prepick iiwa configuration IRIS region when picking
        pick_prepick_iris_region_max_iters: Max number of iterations for generating pick_prepick region.
        pick_iris_regions_save_path: Determines where we save our IRIS region cache when doing initial -> pick planning.
        use_iris_cache_on_first_iter: Uses the IRIS cache from other runs to speed up the first command of this one.
        pick_velocity_limit_factor: What proportion of the robot's total speed we're allowed to go when picking up our object.
        place_velocity_limit_factor: What proportion of the robot's total speed we're allowed to go when placing our object.
        place_iris_home_region_epsilon: Epsilon value when creating IRIS-NP2 around home (prepick) region for pick -> place planning
        place_iris_start_region_epsilon: Epsilon value when creating IRIS-NP2 around start region for pick -> place planning
        place_iris_goal_region_epsilon: Epsilon value when creating IRIS-NP2 around goal region for pick -> place planning
        iiwa_q_initial: Initial rebot configuration used in simulation.
        query_objects: Objects we give "reports" on after every command simulation (position, rotation, etc.). Use model instance names.
        custom_camera_list: Custom list of cameras in the scene to use for doing perception to find pick and place objects/locations.
        grounding_model_size: Size of the grounding model we're using for GroundedSAM2. Can be "tiny" or "base". See https://github.com/IDEA-Research/Grounded-SAM-2 for info on checkpoint downloading.
        sam_model_size: Size of the SAM model we're using for GroundedSAM2. Can be "tiny", "small", "base_plus", or "large". See https://github.com/IDEA-Research/Grounded-SAM-2 for info on checkpoint downloading.
        torch_device: PyTorch Device used to evaluate GroundedSAM. Use "mps" for Metal Performance Shaders (M1 Mac), "cuda" for CUDA, "cpu" for cpu, etc.
    """
    scenario_filename: str = field(
        default="scenarios/living_room_scene_local_paths.yaml"
    )

    verbose: bool = field(default=False)

    verbose_output_save_dir: str = field(default="./media/output")

    log_save_file: str | None = field(default="main_log.log")

    initial_meshcat_debug: bool = field(default=False)
    pause_script_between_commands: bool = field(default=False)
    pause_script_within_commands: bool = field(default=False)
    flush_meshcat_between_commands: bool = field(default=True)
    add_unmasked_point_clouds_to_meshcat: bool = field(default=False)

    # Trajectory params
    gripper_open: Number = field(default=0.107)
    gripper_close: Number = field(default=0)
    prepick_time: Number = field(default=0.5)

    place_z_offset: Number = field(default=0.2)

    grasp_samples: int = field(default=500)
    grasp_ik_pos_tol: Number = field(default=0)
    grasp_prepick_ik_pos_tol: Number = field(default=0)
    grasp_prepick_dist: Number = field(default=0.17)
    grasp_prepick_iters: int = field(default=50)
    grasp_sample_seed: int = field(default=10)

    place_planning_convex_hull_scale: Number = field(default=1.2)
    grasp_prepick_ik_collision_dist: Number = field(default=0.001)

    pick_home_iris_region_epsilon: float = field(default=0.02)
    pick_home_iris_region_max_iters: int = field(default=10)

    pick_prepick_iris_region_epsilon: float = field(default=0.01)
    pick_prepick_iris_region_max_iters: int = field(default=3)

    grasp_iris_region_epsilon: float = field(default=0.001)
    grasp_iris_region_max_iters: int = field(default=1)

    pick_iris_regions_save_path: str = field(
        default="./media/iris_regions_to_grasp.yaml"
    )
    use_iris_cache_on_first_iter: bool = field(default=False)

    # 0.2 is safer, but you can get away with .4 if you're trying to go quicker.
    pick_velocity_limit_factor: Number = field(default=0.4)
    place_velocity_limit_factor: Number = field(default=0.4)

    place_iris_home_region_epsilon: float = field(default=0.01)
    place_iris_start_region_epsilon: float = field(default=0.05)
    place_iris_goal_region_epsilon: float = field(default=0.05)

    iiwa_q_initial: list[Number] = field(
        default_factory=lambda: [0, 0.1, 0, -1.2, 0, 1.6, 0]
    )

    query_objects: list[str] = field(default_factory=lambda: [])
    # TODO: technically won't validate the str part of the list.
    custom_camera_list: list[str] | None = field(default=None)

    # Perception model config
    grounding_model_size: str = field(default="tiny")  # or "base"
    sam_model_size: str = field(default="tiny")  # or "base"
    torch_device: str = field(default="cpu")  # or "base"

    # Reconciliation config
    pick_obj_reconciliation_min_neighbors: int = field(default=2)
    place_loc_reconciliation_min_neighbors: int = field(default=2)

    # TODO: "Resume_From" positions/velocities property to break up simulations?
    # TODO: Set cameras we're using?
    # TODO: GroundedSAM models?
    # TODO: Seed Property?

    @property
    def _path_verbose_output_save_dir(self) -> Path:
        return Path(self.verbose_output_save_dir)

    @property
    def _path_pick_iris_regions_save_path(self) -> Path:
        return Path(self.pick_iris_regions_save_path)

    def __post_init__(self):
        if not validate_dataclass(self):
            raise ValueError("Wrong Types.")


@dataclass(frozen=True)
class GlobalConstants:
    """
    Defines higher-level global constants that are reused constantly throughout script execution.
    """

    # Fields:
    iiwa_q_initial: list[Number] = field(init=False)
    scenario_filename: str = field(init=False)
    gripper_open: float = field(init=False)
    grasp_ik_pos_tol: Number = field(init=False)
    grasp_prepick_ik_pos_tol: Number = field(init=False)
    grasp_prepick_dist: Number = field(init=False)
    grasp_prepick_ik_collision_dist: Number = field(init=False)
    grasp_prepick_iters: int = field(init=False)

    # NOTE: Exists only because there is a possibility for functions depending on this to
    # run without constants ever being defined. In that case, it might be best for the functions
    # to still work instead of constantly returning errors.
    _populate_defaults_instead_of_failing = False
    default_vals: InitVar[dict[str, Any]] = {
        field.name: get_default_val(field) for field in fields(ConstantsConfigInfo)
    }

    _instance = None  # stores singleton

    @staticmethod
    def define_constants(**kwargs):
        """
        Self-created init function in order to allow for easy variable retrieval just calling the regular init method.
        Throws an error if it's already been called once.
        """
        # Create our instance
        instance = GlobalConstants.__new__(GlobalConstants, kwargs=kwargs)

        all_fields = fields(GlobalConstants)
        for field in all_fields:
            default_val = GlobalConstants.default_vals[field.name]  # type: ignore
            field_val = (
                kwargs.get(field.name, default_val)
                if GlobalConstants._populate_defaults_instead_of_failing
                else kwargs[field.name]
            )
            object.__setattr__(
                instance,
                field.name,
                field_val,  # not supporting default vals
            )

        if not validate_dataclass(instance):
            raise ValueError("Wrong Types.")

        return instance

    @staticmethod
    def reset():
        del GlobalConstants._instance
        GlobalConstants._instance = None

    # Functionality for creating a single instance that is then shared continually.
    def __new__(cls, **kwargs):
        if cls._instance is None:
            cls._instance = super(GlobalConstants, cls).__new__(cls)

        elif len(kwargs) != 0:
            # We've already created an instance / run define_constants() already.
            # (also causes errors when trying to run regular init with arguments which is good)
            raise ValueError("Global Constants have already been defined.")

        return cls._instance

    def __post_init__(self, defaults):
        # Populate defaults for fields that don't have them.
        # TODO: Could be made faster with a flag or something to prevent this from running constantly after every init.
        for field in fields(self):
            if not hasattr(self, field.name):
                if GlobalConstants._populate_defaults_instead_of_failing:
                    object.__setattr__(self, field.name, defaults[field.name])
                else:
                    raise AttributeError(
                        f"Attribute {field.name} doesn't exist. Try calling define_constants() first."
                    )
