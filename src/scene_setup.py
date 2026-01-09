import numpy as np
from pathlib import Path
from pydrake.all import (
    Context,
    Diagram,
    DiagramBuilder,
    Meshcat,
    MultibodyPlant,
    RobotDiagram,
    SceneGraphCollisionChecker,
)


from typing import NamedTuple

from helpers import (
    SetStationConfiguration,
    create_living_room_scene,
    create_welded_living_room_scene,
    get_convex_hull_model_index,
    get_iiwa_q_nominal,
)
import logging

from model import create_grounded_SAM_model, GroundedSAMContext
from motion_planning import create_collision_checker_from_station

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


def get_place_collision_checker(
    plant: MultibodyPlant,
    plant_context: Context,
    centered_convex_sdf_path: Path,
    q_for_loading_convex_hull: np.ndarray,
) -> SceneGraphCollisionChecker:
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


def get_pick_collision_checker(
    plant: MultibodyPlant, plant_context: Context
) -> SceneGraphCollisionChecker:
    # DON'T build full diagram so that the RobotDiagram remains the root (needed for a collision checker).
    logger.info("Creating Pick Collision Checker")
    _, iris_station_pick = create_welded_living_room_scene(
        meshcat=None, copy_state_from_plant_and_context=(plant, plant_context)
    )

    pick_scene_collision_checker = create_collision_checker_from_station(
        iris_station_pick, env_collision_padding=0, edge_step_size=0.01
    )

    return pick_scene_collision_checker


def setup_grounded_sam() -> GroundedSAMContext:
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
