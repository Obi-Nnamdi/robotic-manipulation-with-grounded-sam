# Main Script for interacting with Pick and Place System

#### COMMAND LINE PARSING (done early to avoid slow imports)
import argparse
import shutil

# Get config file
parser = argparse.ArgumentParser()
parser.add_argument(
    "-e",
    "--command_file",
    help="Commands File path containing commands. Can be the same file as the constants file.",
    default="./configs/default_commands.yaml",
)
parser.add_argument(
    "-c",
    "--config_file",
    help="Config File path containing constants.",
    default="./configs/default_config.yaml",
)
args = parser.parse_args()

#############

from pydrake.all import StartMeshcat, Meshcat, CompositeTrajectory


import logging

from defs import ConstantsConfigInfo, GlobalConstants, validate_commands
from sim_command import execute_and_simulate_command, sim_trajectories
from script_setup import setup_logging

from scene_setup import (
    create_main_scene,
    setup_grounded_sam,
)
from helpers import (
    clear_meshcat_anim,
    report_on_query_objects,
    save_meshcat_html,
    suspend_meshcat,
    get_file_safe_command_string,
    print_meshcat_camera_position,
    create_position_sliders_for_query_objects,
)


import os
import time
from pathlib import Path
import numpy as np
import yaml
import dataclasses


######### Loading Config and Commands

with open(args.config_file) as f:
    config_data = yaml.safe_load(f)

with open(args.command_file) as f:
    command_data = yaml.safe_load(f)


# Use direct dictionary destructuring to import constants. Relies on yaml and dataclass fields matching exactly.
config = ConstantsConfigInfo(**config_data["constants"])
overrides = config_data.get("overrides", {})

# Define our global constants based on our config.
global_constants = GlobalConstants.define_constants(**dataclasses.asdict(config))

pick_place_commands = validate_commands(command_data["commands"])

##### SETUP ######
if config.verbose:
    os.makedirs(config._path_verbose_output_save_dir, exist_ok=True)
    # Save our config and command files out for later documentation
    shutil.copy(
        args.config_file, config._path_verbose_output_save_dir / "config_file.yaml"
    )
    shutil.copy(
        args.command_file, config._path_verbose_output_save_dir / "command_file.yaml"
    )

# For Mac, add our homebrew folder to the PATH (needed for pydot render diagrams)
current_path = os.environ["PATH"]
os.environ["PATH"] = "/opt/homebrew/bin:" + current_path

logger = logging.getLogger(__name__)
setup_logging(
    logger,
    (
        config._path_verbose_output_save_dir / config.log_save_file
        if config.log_save_file is not None
        else None
    ),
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
main_scene = create_main_scene(meshcat, config)
if config.initial_meshcat_debug:
    suspend_meshcat(meshcat, "Quit Meshcat Camera Debug", print_meshcat_camera_position)
    suspend_meshcat(
        meshcat,
        "Quit Query Object Debug",
        create_position_sliders_for_query_objects(meshcat, config),
    )
    report_on_query_objects(main_scene, config.query_objects)

# Set up Perception Model
grounded_sam_context = setup_grounded_sam(config)

# Keep track of all our trajectories to do a big sim at the end.
all_q_trajs = []
all_wsg_trajs = []

for i, command in enumerate(pick_place_commands):
    # Define subconfig for the command with the proper sub-folder to save things to.
    output_folder = (
        config._path_verbose_output_save_dir
        / f"command_{i}_{get_file_safe_command_string(command)}"
    )

    # Get the overrides for the command (if any)
    command_overrides = overrides.get(f"command_{i+1}", {})
    logger.info("Command Overrides: %s", command_overrides)

    command_subconfig = dataclasses.replace(
        config, verbose_output_save_dir=str(output_folder), **command_overrides
    )
    GlobalConstants.reset()
    GlobalConstants.define_constants(**dataclasses.asdict(command_subconfig))

    logger.info("Globals: %s", GlobalConstants())

    if command_subconfig.verbose:
        os.makedirs(command_subconfig._path_verbose_output_save_dir, exist_ok=True)
        logger.info(
            f"Output Subfolder: {command_subconfig._path_verbose_output_save_dir.absolute()}"
        )

    use_iris_cache = i != 0 or config.use_iris_cache_on_first_iter
    command_q_traj, command_wsg_traj, current_sim_positions, current_sim_velocities = (
        execute_and_simulate_command(
            command,
            grounded_sam_context,
            main_scene,
            iiwa_q_initial=np.array(config.iiwa_q_initial),
            use_iris_cache=use_iris_cache,
            meshcat=meshcat,
            config=command_subconfig,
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

    report_on_query_objects(main_scene, config.query_objects)

    if len(pick_place_commands) > 1:
        clear_meshcat_anim(meshcat)

    if config.flush_meshcat_between_commands:
        meshcat.Flush()  # wait for meshcat to finish sending data to browser.
if len(pick_place_commands) > 1:
    logger.info(
        "All Commands Executed, simulating all commands at once from beginning."
    )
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
