# Main Script for interacting with Pick and Place System
# TODO: Define Commands, and implement main loop.
# TODO: Add YAML caching for faster region generation

from pydrake.all import StartMeshcat, Meshcat, CompositeTrajectory


import logging

from defs import PickPlaceCommandType
from sim_command import execute_and_simulate_command, sim_trajectories
from script_setup import setup_logging

from scene_setup import (
    create_main_scene,
    setup_grounded_sam,
)
from helpers import (
    clear_meshcat_anim,
    get_iiwa_q_nominal,
    save_meshcat_html,
    suspend_meshcat,
    get_file_safe_command_string,
)


import os
import time
from pathlib import Path
import numpy as np


######### Constants
VERBOSE = True  # Requires a fair amount of hard drive space (~500 MB for 2 commands) if True. Saves meshcat pages, camera images, logs, etc.
VERBOSE_OUTPUT_SAVE_DIR = Path("./media/output")

PAUSE_SCRIPT_BETWEEN_COMMANDS = False  # If True, the script freezes in between commands and you click a meshcat button to resume.
FLUSH_MESHCAT_BETWEEN_COMMANDS = True  # Allow meshcat to "catch up" between commands (good when watching script progress on a browser)

Q_INITIAL = np.array(get_iiwa_q_nominal())  # Initial Q configuration of iiwa.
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
if VERBOSE:
    os.makedirs(VERBOSE_OUTPUT_SAVE_DIR, exist_ok=True)

# For Mac, add our homebrew folder to the PATH (needed for pydot render diagrams)
current_path = os.environ["PATH"]
os.environ["PATH"] = "/opt/homebrew/bin:" + current_path

logger = logging.getLogger(__name__)
setup_logging(logger, VERBOSE_OUTPUT_SAVE_DIR / LOG_SAVE_FILE, VERBOSE)

##############################################################################
#                                  START SCRIPT                              #
##############################################################################

logger.info("Initializing Script")
start_time = time.perf_counter()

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
logger.info("Click the link above to open Meshcat in your browser!")


# Create media folder
# TODO: make more explicit why we need this folder through code reorg?
# Comes from convex hull.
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
        VERBOSE_OUTPUT_SAVE_DIR / f"command_{i}_{get_file_safe_command_string(command)}"
    )
    if VERBOSE:
        os.makedirs(debug_folder, exist_ok=True)
    use_iris_cache = i != 0 or USE_IRIS_CACHE_ON_FIRST_ITER

    command_q_traj, command_wsg_traj, current_sim_positions, current_sim_velocities = (
        execute_and_simulate_command(
            command,
            grounded_sam_context,
            main_scene,
            iiwa_q_initial=Q_INITIAL,
            verbose=VERBOSE,
            verbose_save_dir=debug_folder,
            gripper_open_val=GRIPPER_OPEN,
            gripper_close_val=GRIPPER_CLOSE,
            place_z_offset=PLACE_Z_OFFSET,
            grasp_samples=GRASP_SAMPLES,
            grasp_iris_region_epsilon=GRASP_IRIS_REGION_EPSILON,
            pick_iris_regions_save_path=PICK_IRIS_REGIONS_SAVE_PATH,
            use_iris_cache=USE_IRIS_CACHE_ON_FIRST_ITER,
            pick_velocity_limit_factor=PICK_VELOCITY_LIMIT_FACTOR,
            place_velocity_limit_factor=PLACE_VELOCITY_LIMIT_FACTOR,
            meshcat=meshcat,
        )
    )

    all_q_trajs.append(command_q_traj)
    all_wsg_trajs.append(command_wsg_traj)

    if PAUSE_SCRIPT_BETWEEN_COMMANDS:
        # Wait for user input before next command, where they can see what happened.
        suspend_meshcat(meshcat, "Continue")

    logger.info("Updating Main Plant with Sim State (Position, Velocity)")
    main_scene.plant.SetPositions(main_scene.plant_context, current_sim_positions)
    main_scene.plant.SetVelocities(main_scene.plant_context, current_sim_velocities)
    main_scene.diagram.ForcedPublish(main_scene.context)

    clear_meshcat_anim(meshcat)
    if FLUSH_MESHCAT_BETWEEN_COMMANDS:
        meshcat.Flush()  # wait for meshcat to finish sending data to browser.

logger.info("All Commands Executed, simulating all commands at once from beginning.")
full_q_traj = CompositeTrajectory.AlignAndConcatenate(all_q_trajs)
full_wsg_traj = CompositeTrajectory.AlignAndConcatenate(all_wsg_trajs)
sim_trajectories(full_q_traj, full_wsg_traj, meshcat)

if VERBOSE:
    final_html_save_path = VERBOSE_OUTPUT_SAVE_DIR / "full_sim.html"
    save_meshcat_html(meshcat, final_html_save_path)

end_time = time.perf_counter()
logger.info(
    f"Finished simulating {len(pick_place_commands)} commands in {end_time - start_time:.2f}s"
)
suspend_meshcat(meshcat, "Quit")
