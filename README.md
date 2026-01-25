# Robotic Manipulation using Grounded-SAM2 for Scene Understanding

- [Robotic Manipulation using Grounded-SAM2 for Scene Understanding](#robotic-manipulation-using-grounded-sam2-for-scene-understanding)
  - [Gallery](#gallery)
  - [About](#about)
  - [Installing](#installing)
    - [VSCode DevContainer Install](#vscode-devcontainer-install)
    - [Local Install](#local-install)
  - [Running Code](#running-code)
    - [Config Files](#config-files)
    - [Scenario Files](#scenario-files)

## Gallery
|  "meat can to white bin" | "letter and mustard bottle to bin"  |  "cracker and sugar box to bin" |
|---|---|---|
|  ![Meat can to white bin sim result](public/media/can_off_floor.gif) |  ![letter and mustard bottle to bin sim result](public/media/mustard_letter_to_bin.gif) |  ![cracker and sugar box to bin to bin sim result](public/media/shelf_boxes_to_bin.gif) |
## About

This repository implements Pick and Place with Grounded SAM for the final project of MIT's [6.4212 Robotic Manipulation Class](https://manipulation.csail.mit.edu/Fall2025/) (Fall '25 semester). Using cameras placed around the scene, an iiwa robot is able to segment out and grasp objects (specified via natural language) from a simulated scene and place them in their specified target location.

Technical details and design decisions of this project are described in [this paper](https://drive.google.com/file/d/1JsE0Jhd0BIxuvwb6MIXUupjtrb3LZKDS/view?usp=sharing).

## Installing
This project uses elements of the course-provided "[manipulation](https://github.com/RussTedrake/manipulation)" library.

### VSCode DevContainer Install
If you're interested in using Docker to setup an isolated dev environment to install and run this project in, use the VSCode "[Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)" extension (ms-vscode-remote.remote-containers). Open the root folder of this repository, and press ⌘⇧P / Ctrl⇧P → “Dev Containers: Reopen in Container”.

Note that for Mac Apple Silicon users, you will be unable to take advantage of MPS (Metal Performance Shaders) to accelerate Grounded-SAM2 inference and will have to run it purely on the CPU (which is significantly slower).

### Local Install
To run locally, install the dependencies listed in [requirements.txt](requirements.txt) using pip (e.g. `pip install -r requirements.txt`).

To install the auxiliary dependencies of the project (in [requirements.user.txt](requirements.user.txt)) run `pip install -r requirements.user.txt`.

## Running Code
The [./src](src) folder contains all relevant code for the project. The main entrypoint is the [main.py](src/main.py) file, which takes two command-line arguments for .yaml files specifying the configuration parameters and pick -> place commands to execute. Example usage is as follows:

```bash
cd src # important for proper module importing
python main.py -c <config_file_relative_to_src> -e <command_file_relative_to_src>

# e.g.
python main.py -c ./configs/default_config.yaml -e ./configs/default_commands.yaml
```

By default, a single Drake Meshcat instance will be created and used to display all steps of setting up and simulating the provided commands. Following execution, the user will be able to view the simulation results directly in their browser. If you're interested in saving intermediate simulation results to your disk, you can do so via the "verbose" parameter in a config file (note that the disk space required is substatantial, around 500MB for two commands).

### Config Files
Config and command files are .yaml files that have their data under specific keys of "constants" and "commands" respectively (command-specific overrides can also be specified under an "overrides" key in the config file). Because of this specification, the command and config file can be the same .yaml file with multiple top-level keys.

Examples of config/command files are in the [configs](src/configs) directory. Full documentation for config parameters can be found under the `ConstantsConfigInfo` class in [defs](src/defs.py). All config parameters have associated defaults, so parameters only need to be specified if being overriden.

### Scenario Files
Config files specify what simulation enviroment to execute the pick and place system in via a link to a "scenario file". These files are in the standard .yaml scenario format from the Drake library (more documentation [here](https://drake.mit.edu/doxygen_cxx/group__yaml__serialization.html)).

A main ["living room"](src/scenarios/living_room_scene_relative_paths.yaml) scenario file and some variations are included in the [scenarios](src/scenarios) directory. If creating your own, ensure that you don't change the code / order for the iiwa and wsg model drivers to ensure that the scenarios can be set up properly (specifically, leave the `model_drivers` block at the end unchanged and always keep the iiwa `add_model` directive near the beginning). However, you can change and move around as many obstacles and cameras as you want.