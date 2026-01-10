from pydrake.all import Context, Diagram, DiagramBuilder, MultibodyPlant, RobotDiagram


import typing
import types
from typing import NamedTuple, Tuple, Union

from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class GlobalConstants:
    """
    Defines higher-level global constants that are reused constantly throughout script execution.
    """

    # Fields:
    q_initial_arr: list[Number] = field(
        default_factory=lambda: [0, 0.1, 0, -1.2, 0, 1.6, 0]
    )
    scenario_filename: str = field(
        default="scenarios/living_room_scene_local_paths.yaml"
    )

    _instance = None  # stores singleton

    # Singleton instance
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GlobalConstants, cls).__new__(cls)
        return cls._instance

    def __post_init__(self):
        if not validate_dataclass(self):
            raise ValueError("Wrong Types.")


@dataclass(frozen=True)
class ConstantsConfigInfo:
    """
    Information for Configuring our Main Pick-Place Script.

    Attributes:
        verbose: Enable more detailed output written to a folder on disk specified by `verbose_output_save_dir`.
          Requires a fair amount of hard drive space (~500 MB for 2 commands) if True. Saves meshcat pages, camera images, logs, etc.
        verbose_output_save_dir: When using a relative path, defined from /src working directory.
        log_save_file: Name of log file generated in `verbose_output_save_dir` when `verbose` is `True`.
        pause_script_between_commands: If True, the script freezes in between commands and you click a meshcat button to resume.
        flush_meshcat_between_commands: Allow meshcat to "catch up" between commands (good when watching script progress on a browser)
        gripper_open: Open joint value for gripper.
        gripper_close: Closed joint value for gripper.
        place_z_offset: How far (in meters) we put our gripper above the identified place location's bounding box.
        grasp_samples: Increase to get more (potentially better) antipodal grasp samples. 1000 samples isn't too bad for performance.
        grasp_iris_region_epsilon: Value used when generating IRIS regions for our grasp when picking object. Lower is more likely to be correct, but will take longer.
        pick_iris_regions_save_path: Determines where we save our IRIS region cache when doing initial -> pick planning.
        use_iris_cache_on_first_iter: Uses the IRIS cache from other runs to speed up the first command of this one.
        pick_velocity_limit_factor: What proportion of the robot's total speed we're allowed to go when picking up our object.
        place_velocity_limit_factor: What proportion of the robot's total speed we're allowed to go when placing our object.
        place_iris_home_region_epsilon: Epsilon value when creating IRIS-NP2 around home (prepick) region for pick -> place planning
        place_iris_start_region_epsilon: Epsilon value when creating IRIS-NP2 around start region for pick -> place planning
        place_iris_goal_region_epsilon: Epsilon value when creating IRIS-NP2 around goal region for pick -> place planning
    """

    verbose: bool = field(default=False)

    verbose_output_save_dir: str = field(default="./media/output")

    log_save_file: str = field(default="main_log.log")

    pause_script_between_commands: bool = field(default=False)
    flush_meshcat_between_commands: bool = field(default=True)

    gripper_open: Number = field(default=0.107)
    gripper_close: Number = field(default=0)
    place_z_offset: Number = field(default=0.2)

    grasp_samples: int = field(default=500)
    grasp_iris_region_epsilon: float = field(default=0.001)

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

    # TODO: Set Scenario file? (would have to change how I parse pretty wildly since I have hacks around it) - maybe set a global variable in the defs file? Idk.
    # E.g. use a singleton or something like this? https://www.index.dev/blog/how-to-set-global-variables-python
    # TODO: Set cameras we're using?
    # TODO: GroundedSAM models?
    # TODO: q_initial?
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
        actual_type = typing.get_origin(field_def.type) or field_def.type
        if isinstance(field_def.type, types.UnionType) or actual_type == typing.Union:
            # Handles both unions typed with pipe (|) and type defined unions (Number)
            actual_type = field_def.type.__args__

        logger.debug(f"{actual_type = }")
        actual_value = getattr(obj, field_name)
        if actual_value is not None and not isinstance(actual_value, actual_type):
            logger.error(
                f"\t{field_name}: '{type(actual_value)}' instead of '{field_def.type}'"
            )
            ret = False

        if actual_type == list:
            sub_type = field_def.type.__args__
            for sub_val in actual_value:
                if not isinstance(sub_val, sub_type):
                    logger.error(
                        f"\t{field_name}: {sub_val} (type {type(sub_val)}) is not one of {sub_type}."
                    )
                    ret = False

    return ret
