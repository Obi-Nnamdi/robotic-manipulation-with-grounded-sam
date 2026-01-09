from pydrake.all import Context, Diagram, DiagramBuilder, MultibodyPlant, RobotDiagram


from typing import NamedTuple, Tuple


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