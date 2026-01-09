# Main Script for interacting with Pick and Place System

#### COMMAND LINE PARSING (done early to avoid slow imports)
import argparse

# Get config file
parser = argparse.ArgumentParser()
parser.add_argument(
    "-c",
    "--config_file",
    help="Config File path containing commands and constants.",
    default="./configs/default_config.yaml",
)
args = parser.parse_args()

#############

from pydrake.all import StartMeshcat, Meshcat, CompositeTrajectory


import logging

from defs import ConstantsConfigInfo, PickPlaceCommandType
from sim_command import execute_and_simulate_command, sim_trajectories
from script_setup import setup_logging

from scene_setup import (
    create_main_scene,
    setup_grounded_sam,
)
from helpers import (
    clear_meshcat_anim,
    get_dict_value,
    get_iiwa_q_nominal,
    save_meshcat_html,
    suspend_meshcat,
    get_file_safe_command_string,
)


import os
import time
from pathlib import Path
import numpy as np
import yaml


######### Loading Config and Commands

with open(args.config_file) as f:
    config_data = yaml.safe_load(f)

commands_config = config_data["commands"]
constants: dict = config_data["constants"]

# Direct dictionary restructuring, relies on yaml and dataclass fields matching exactly.
config = ConstantsConfigInfo(**config_data["constants"])

# TODO: Would need to modify a few functions to have this be a config parameter
Q_INITIAL = np.array(get_iiwa_q_nominal())  # Initial Q configuration of iiwa.

pick_place_commands: list[PickPlaceCommandType] = [
    ("light blue letter.", "white box bin."),
    ("mustard bottle on table.", "white box bin."),
    # ("mustard bottle.", "white box bin."), # Requires "base" grounding model
    # ("blue can.", "white box bin."),
]

#########

##### SETUP ######
if config.verbose:
    os.makedirs(config._path_verbose_output_save_dir, exist_ok=True)

# For Mac, add our homebrew folder to the PATH (needed for pydot render diagrams)
current_path = os.environ["PATH"]
os.environ["PATH"] = "/opt/homebrew/bin:" + current_path

logger = logging.getLogger(__name__)
setup_logging(
    logger,
    config._path_verbose_output_save_dir / config.log_save_file,
    config.verbose,
)

##############################################################################
#                                  START SCRIPT                              #
##############################################################################

logger.info("Initializing Script")
logger.info("Using Config File %s", Path(args.config_file).absolute())
logger.info("Config: %s", config)

start_time = time.perf_counter()

logger.info("Commands: %s", pick_place_commands)


# Start meshcat for visualization
meshcat = StartMeshcat()
assert isinstance(meshcat, Meshcat)
logger.info("Click the link above to open Meshcat in your browser!")


# Create media folder
# TODO: make more explicit why we specifically need to declare this through code reorg?
# (It comes from the convex hull saving function).
if not os.path.exists("./media"):
    logger.debug("Creating Media Directory")
    os.mkdir("./media")


# ### Creating Living Room and Publishing Context
main_scene = create_main_scene(meshcat)

# Set up Perception Model
grounded_sam_context = setup_grounded_sam()

# Keep track of all our trajectories to do a big sim at the end.
all_q_trajs = []
all_wsg_trajs = []

for i, command in enumerate(pick_place_commands):
    debug_folder = (
        config._path_verbose_output_save_dir
        / f"command_{i}_{get_file_safe_command_string(command)}"
    )
    if config.verbose:
        os.makedirs(debug_folder, exist_ok=True)

    use_iris_cache = i != 0 or config.use_iris_cache_on_first_iter
    command_q_traj, command_wsg_traj, current_sim_positions, current_sim_velocities = (
        execute_and_simulate_command(
            command,
            grounded_sam_context,
            main_scene,
            iiwa_q_initial=Q_INITIAL,
            verbose=config.verbose,
            verbose_save_dir=debug_folder,
            gripper_open_val=config.gripper_open,
            gripper_close_val=config.gripper_close,
            place_z_offset=config.place_z_offset,
            grasp_samples=config.grasp_samples,
            grasp_iris_region_epsilon=config.grasp_iris_region_epsilon,
            pick_iris_regions_save_path=config._path_pick_iris_regions_save_path,
            use_iris_cache=config.use_iris_cache_on_first_iter,
            pick_velocity_limit_factor=config.pick_velocity_limit_factor,
            place_velocity_limit_factor=config.place_velocity_limit_factor,
            meshcat=meshcat,
        )
    )

    all_q_trajs.append(command_q_traj)
    all_wsg_trajs.append(command_wsg_traj)

    if config.pause_script_between_commands:
        # Wait for user input before next command, where they can see what happened.
        suspend_meshcat(meshcat, "Continue")

    logger.info("Updating Main Plant with Sim State (Position, Velocity)")
    main_scene.plant.SetPositions(main_scene.plant_context, current_sim_positions)
    main_scene.plant.SetVelocities(main_scene.plant_context, current_sim_velocities)
    main_scene.diagram.ForcedPublish(main_scene.context)

    clear_meshcat_anim(meshcat)
    if config.flush_meshcat_between_commands:
        meshcat.Flush()  # wait for meshcat to finish sending data to browser.

logger.info("All Commands Executed, simulating all commands at once from beginning.")
full_q_traj = CompositeTrajectory.AlignAndConcatenate(all_q_trajs)
full_wsg_traj = CompositeTrajectory.AlignAndConcatenate(all_wsg_trajs)
sim_trajectories(full_q_traj, full_wsg_traj, meshcat)

if config.verbose:
    final_html_save_path = config._path_verbose_output_save_dir / "full_sim.html"
    save_meshcat_html(meshcat, final_html_save_path)

end_time = time.perf_counter()
logger.info(
    f"Finished simulating {len(pick_place_commands)} commands in {end_time - start_time:.2f}s"
)
suspend_meshcat(meshcat, "Quit")
