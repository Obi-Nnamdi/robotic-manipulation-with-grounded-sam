from pydrake.all import (
    DiagramBuilder,
    Simulator,
    StartMeshcat,
    RobotDiagram,
    Diagram,
    PointCloud,
    RgbdSensor,
    RigidTransform,
    CameraInfo,
    ImageDepth32F,
    Context,
)


import argparse
import os
import sys
import cv2
import json
import torch
import typing
import numpy as np
import supervision as sv
import pycocotools.mask as mask_util
from pathlib import Path
from supervision.draw.color import ColorPalette
from PIL import Image
from dataclasses import astuple, dataclass
from helpers import convert_depth_img_to_pc
import matplotlib.pyplot as plt
from manipulation import running_as_notebook

from alive_progress import alive_it, alive_bar

import logging

logger = logging.getLogger(__name__)

# SELF-ADDED: Add grounding dino folder at the beginning of system path to get proper imports
# Source - https://stackoverflow.com/a/77046671
# Posted by jsbueno
# Retrieved 2025-12-01, License - CC BY-SA 4.0

sys.path.insert(0, str(Path(os.getcwd()) / "./Grounded_SAM_2"))

from utils.supervision_utils import CUSTOM_COLOR_MAP
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

####

from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection 

"""
Hyper parameters
"""


@dataclass
class GroundedSAMContext:
    """Keeps track of items needed to run GroundedSAM."""

    sam2_model: "typing.Any"
    sam2_predictor: SAM2ImagePredictor
    processor: "typing.Any"
    grounding_model: "typing.Any"
    device: str


@dataclass
class GroundedSAMResults:
    """Keeps track of outputs from GroundedSAM."""

    masks: np.ndarray  # (n, H, W)
    scores: np.ndarray  # (n,)
    logits: np.ndarray  # (n, 256, 256)
    input_boxes: np.ndarray  # Input boxes the grounding model puts into SAM
    grounding_results: list[dict[str, "typing.Any"]]  # results from grounded model
    """
    Results is a list of dict with the following structure:
    [
        {
            'scores': tensor([0.7969, 0.6469, 0.6002, 0.4220], device='cuda:0'), 
            'labels': ['car', 'tire', 'tire', 'tire'], 
            'boxes': tensor([[  89.3244,  278.6940, 1710.3505,  851.5143],
                            [1392.4701,  554.4064, 1628.6133,  777.5872],
                            [ 436.1182,  621.8940,  676.5255,  851.6897],
                            [1236.0990,  688.3547, 1400.2427,  753.1256]], device='cuda:0')
        }
    ]
    """
    original_image: Image.Image  # Alias to original passed-in image


@dataclass
class GroundedSAMBatchedResults:
    """Keeps track of batched outputs from GroundedSAM."""

    masks: list[np.ndarray]  # each element has (n, H, W)
    scores: list[np.ndarray]  # each element has (n,)
    logits: list[np.ndarray]  # (n, 256, 256)
    input_boxes: list[np.ndarray]  # Input boxes the grounding model puts into SAM
    grounding_results: list[dict[str, "typing.Any"]]  # results from grounded model
    """
    Results is a list of dict with the following structure:
    [
        {
            'scores': tensor([0.7969, 0.6469, 0.6002, 0.4220], device='cuda:0'), 
            'labels': ['car', 'tire', 'tire', 'tire'], 
            'boxes': tensor([[  89.3244,  278.6940, 1710.3505,  851.5143],
                            [1392.4701,  554.4064, 1628.6133,  777.5872],
                            [ 436.1182,  621.8940,  676.5255,  851.6897],
                            [1236.0990,  688.3547, 1400.2427,  753.1256]], device='cuda:0')
        }
    ]
    """
    original_images: list[Image.Image]  # Alias to original passed-in image


def create_grounded_SAM_model(
    *, sam2_checkpoint: str, sam2_model_cfg: str, grounding_model: str, device: str
) -> GroundedSAMContext:

    # environment settings
    # use bfloat16
    torch.autocast(device_type=device, dtype=torch.bfloat16).__enter__()

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
        # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # build SAM2 image predictor
    sam2_model = build_sam2(sam2_model_cfg, sam2_checkpoint, device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    # build grounding dino from huggingface
    model_id = grounding_model
    processor = AutoProcessor.from_pretrained(model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(
        device
    )

    return GroundedSAMContext(
        sam2_model, sam2_predictor, processor, grounding_model, device
    )


def run_grounded_model_on_image(
    *, grounded_sam_context: GroundedSAMContext, image: Image.Image, text_prompt: str
) -> GroundedSAMResults | None:
    """
    Run the Grounding Dino Model on an image.
    VERY important: text queries need to be **lowercased** + end with a **dot**.
    Returns None if GroundedSAM couldn't find anything for the image.
    """

    # Unroll our context object
    sam2_model = grounded_sam_context.sam2_model
    sam2_predictor = grounded_sam_context.sam2_predictor
    processor = grounded_sam_context.processor
    grounding_model = grounded_sam_context.grounding_model
    device = grounded_sam_context.device

    # environment settings
    # use bfloat16
    torch.autocast(device_type=device, dtype=torch.bfloat16).__enter__()

    sam2_predictor.set_image(np.array(image.convert("RGB")))

    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.4,
        text_threshold=0.3,
        target_sizes=[image.size[::-1]],
    )

    """
    Results is a list of dict with the following structure:
    [
        {
            'scores': tensor([0.7969, 0.6469, 0.6002, 0.4220], device='cuda:0'), 
            'labels': ['car', 'tire', 'tire', 'tire'], 
            'boxes': tensor([[  89.3244,  278.6940, 1710.3505,  851.5143],
                            [1392.4701,  554.4064, 1628.6133,  777.5872],
                            [ 436.1182,  621.8940,  676.5255,  851.6897],
                            [1236.0990,  688.3547, 1400.2427,  753.1256]], device='cuda:0')
        }
    ]
    """

    # get the box prompt for SAM 2
    input_boxes: np.ndarray = results[0]["boxes"].cpu().numpy()

    if input_boxes.size == 0:
        # Grounding model couldn't find anything.
        return None

    masks, scores, logits = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )

    return GroundedSAMResults(masks, scores, logits, input_boxes, results, image)


def run_grounded_model_for_each_image(
    *,
    grounded_sam_context: GroundedSAMContext,
    images: list[Image.Image],
    text_prompt: str,
) -> list[GroundedSAMResults | None]:
    """
    Returns None if GroundedSAM couldn't find anything for the image.
    """

    return [
        run_grounded_model_on_image(
            grounded_sam_context=grounded_sam_context,
            image=image,
            text_prompt=text_prompt,
        )
        for image in alive_it(images, title="Inference Progress: ")
    ]


def run_grounded_model_on_batch_images(
    *,
    grounded_sam_context: GroundedSAMContext,
    images: list[Image.Image],
    text_prompt: str,
) -> GroundedSAMBatchedResults:
    """
    Shouldn't be used normally. Requires that every image has an object that can be identified by the gruonding model or throws an error.
    """
    # Unroll our context object
    sam2_model = grounded_sam_context.sam2_model
    sam2_predictor = grounded_sam_context.sam2_predictor
    processor = grounded_sam_context.processor
    grounding_model = grounded_sam_context.grounding_model
    device = grounded_sam_context.device

    # environment settings - use bfloat16
    torch.autocast(device_type=device, dtype=torch.bfloat16).__enter__()

    # Put images into our SAM2 Predictor
    converted_images = [np.array(image.convert("RGB")) for image in images]
    sam2_predictor.set_image_batch(converted_images)

    # Create text_queries for each image by duplicating the same text prompt
    # https://huggingface.co/docs/transformers/en/tasks/zero_shot_object_detection#batch-processing
    text_queries = [text_prompt for i in range(len(images))]

    inputs = processor(images=images, text=text_queries, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.4,
        text_threshold=0.3,
        target_sizes=[image.size[::-1] for image in images],
    )

    # get the box prompts for SAM 2
    input_box_batch = [result["boxes"].cpu().numpy() for result in results]
    print(f"{input_box_batch = }")

    masks, scores, logits = sam2_predictor.predict_batch(
        point_coords_batch=None,  # type: ignore
        point_labels_batch=None,  # type: ignore
        box_batch=input_box_batch,
        multimask_output=False,
    )

    return GroundedSAMBatchedResults(
        masks, scores, logits, input_box_batch, results, images
    )


def convert_grounded_SAM_output_to_masked_pcs(
    camera_names: list[str],
    model_results: list[GroundedSAMResults | None],
    station: RobotDiagram,
    root_context: Context,
) -> dict[str, PointCloud]:
    """
    Convert Grounded SAM Results from multiple cameras into a dictionary from cameras
    to Drake Point Clouds of the GroundedSAM mask in world space.
    """
    cam_point_clouds: dict[str, PointCloud] = {}
    station_context = station.GetMyContextFromRoot(root_context)

    for cam, result in zip(camera_names, model_results):
        if result is None:
            continue
        # Get camera pose
        camera_system = station.GetSubsystemByName(f"rgbd_sensor_{cam}")
        assert isinstance(camera_system, RgbdSensor)
        camera_context = camera_system.GetMyContextFromRoot(root_context)
        camera_pose = camera_system.body_pose_in_world_output_port().Eval(
            camera_context
        )
        assert isinstance(camera_pose, RigidTransform)

        # Get depth image
        depth_image = station.GetOutputPort(f"{cam}.depth_image").Eval(station_context)
        assert isinstance(depth_image, ImageDepth32F)

        camera_info = (
            camera_system.GetDepthRenderCamera(camera_context).core().intrinsics()
        )
        assert isinstance(camera_info, CameraInfo)

        # Get each mask from our result if there are multiple
        if len(result.masks.shape) == 4:
            # More than one mask (shape is n x (1, 480, 680))
            all_picture_masks = list(result.masks)  # list over first axis (1, 480, 680)
        else:
            all_picture_masks = [result.masks]

        # Convert all our masks to point clouds and name them based on our camera
        for i, mask in enumerate(all_picture_masks):
            cam_point_clouds[f"{cam}_{i}"] = convert_depth_img_to_pc(
                camera_info, camera_pose, depth_image, np.squeeze(mask)
            )

    return cam_point_clouds


def visualize_grounded_sam_results_single_image(
    output: GroundedSAMResults, output_dir: Path | None = None
) -> np.ndarray:

    masks, scores, logits, input_boxes, results, image = astuple(output)

    # create output directory
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    """
    Post-process the output of the model to get the masks, scores, and logits for visualization
    """
    # convert the shape to (n, H, W)
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    confidences = results[0]["scores"].cpu().numpy().tolist()
    class_names = results[0]["labels"]
    class_ids = np.array(list(range(len(class_names))))

    labels = [
        f"{class_name} {confidence:.2f}"
        for class_name, confidence in zip(class_names, confidences)
    ]

    """
    Visualize image with supervision useful API
    """
    # PIL -> CV2 image conversion
    # Source - https://stackoverflow.com/a/48602446
    numpy_image = np.array(image)
    img = cv2.cvtColor(numpy_image, cv2.COLOR_RGB2BGR)

    detections = sv.Detections(
        xyxy=input_boxes,  # (n, 4)
        mask=masks.astype(bool),  # (n, h, w)
        class_id=class_ids,
    )

    """
    Note that if you want to use default color map,
    you can set color=ColorPalette.DEFAULT
    """
    box_annotator = sv.BoxAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
    annotated_frame = box_annotator.annotate(scene=img.copy(), detections=detections)

    label_annotator = sv.LabelAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame, detections=detections, labels=labels
    )
    if output_dir:
        cv2.imwrite(
            os.path.join(output_dir, "groundingdino_annotated_image.jpg"),
            annotated_frame,
        )

    mask_annotator = sv.MaskAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
    annotated_frame = mask_annotator.annotate(
        scene=annotated_frame, detections=detections
    )
    if output_dir:
        cv2.imwrite(
            os.path.join(output_dir, "grounded_sam2_annotated_image_with_mask.jpg"),
            annotated_frame,
        )

    # Convert back to RGB from BGR
    return np.flip(annotated_frame, axis=2)


def visualize_grounded_sam_results_batch_images(
    output: GroundedSAMBatchedResults, output_dir: Path | None = None
) -> list[np.ndarray]:

    # Lazy implementation - visualize mini outputs instead of writing a whole new function
    annotated_images = []
    for i in range(len(output.original_images)):
        mini_output = GroundedSAMResults(
            masks=output.masks[i],
            scores=output.scores[i],
            logits=output.logits[i],
            input_boxes=output.input_boxes[i],
            grounding_results=[output.grounding_results[i]],
            original_image=output.original_images[i],
        )

        annotated_images.append(
            visualize_grounded_sam_results_single_image(mini_output, None)
        )

    # create output directory and save images
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        for i, annotated_frame in enumerate(annotated_images):
            cv2.imwrite(
                os.path.join(
                    output_dir, f"{i}_grounded_sam2_annotated_image_with_mask.jpg"
                ),
                annotated_frame,
            )

    return annotated_images


def plot_grounded_sam_results(
    cameras: list[str],
    camera_images: list[Image.Image],
    grounded_sam_results: list[GroundedSAMResults | None],
    save_location: os.PathLike | None = None,
):
    fig, axes = plt.subplots(
        1, len(cameras), figsize=(5 * len(cameras), 4), constrained_layout=True
    )
    for result, ax, camera_name, original_img in zip(
        grounded_sam_results, axes, cameras, camera_images
    ):
        if result is not None:
            annotated_img = visualize_grounded_sam_results_single_image(result)
            ax.imshow(annotated_img)

        else:
            ax.imshow(original_img)

        ax.set_title(f"{camera_name} Grounded Dino Segmentation")
        ax.axis("off")

    if running_as_notebook:
        plt.show()
    elif save_location is not None:
        plot_name = save_location
        plt.savefig(plot_name)
        logger.debug(f"Saved plot to {plot_name}.")


if __name__ == "__main__":
    print("Creating SAM Context")
    sam2_checkpoint = "./Grounded_SAM_2/checkpoints/sam2.1_hiera_tiny.pt"
    sam2_model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
    grounding_model = "IDEA-Research/grounding-dino-tiny"

    device = "mps"
    context = create_grounded_SAM_model(
        sam2_checkpoint=sam2_checkpoint,
        sam2_model_cfg=sam2_model_cfg,
        grounding_model=grounding_model,
        device=device,
    )
    print("Running Inference")

    image = Image.open("./media/camera3_rgb_image.jpeg")
    image2 = Image.open("./media/camera2_rgb_image.jpeg")
    text_prompt = "meat can."
    output_dir = Path("media/grounded_sam2_demo")

    # results = run_grounded_model_on_image(
    #     grounded_sam_context=context,
    #     image=image,
    #     text_prompt=text_prompt,
    # )
    # results = run_grounded_model_on_batch_images(
    #     grounded_sam_context=context,
    #     images=[image, image2],
    #     text_prompt=text_prompt,
    # )
    results = run_grounded_model_for_each_image(
        grounded_sam_context=context,
        images=[image, image2],
        text_prompt=text_prompt,
    )

    print(f"{results[0] = }")

    for result in results:
        if result is not None:
            visualize_grounded_sam_results_single_image(result, output_dir=output_dir)

    print("Visualizing Output")
    # visualize_grounded_sam_results_single_image(results, output_dir=output_dir)
    # visualize_grounded_sam_results_batch_images(results, output_dir=output_dir)
