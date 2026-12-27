## { SCRIPT
"""
Let the ground warm the air until clouds form by themselves, and save an animation for each type of cloud.

Run it with `uv run demos/demo_cloud_types.py`; the animations are saved next to it. It takes a few minutes. To make the animations in `gallery/`, set `SAVE_TO_GALLERY` first; that takes about five minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy
from PIL import Image

## personal
from hlidskjalf import render_pictures
from hlidskjalf.scene_types import OrbitCamera
from huginn import manage_log

## local
from cloud_renderer import cloud_conditions, condense_water, move_air, shine_light, show_grown_clouds
from cloud_renderer.cloud_conditions import CloudConditions

##
## === GLOBAL PARAMS
##

## finer cells and larger pictures, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
CELL_WIDTH: float = 64.0 if SAVE_TO_GALLERY else 100.0
## the types that README.md shows
GALLERY_TYPES: tuple[str, ...] = ("small_puffs", "heaps")
NUM_PIXELS_X: int = 480 if SAVE_TO_GALLERY else 320
NUM_PASSES: int = 4 if SAVE_TO_GALLERY else 1
SCENE_WIDTH: float = 6400.0
SCENE_HEIGHT: float = 4800.0
## clouds are rounded off over this distance at the sides of the scene
EDGE_WIDTH: float = 600.0
## the animation shows this stretch of time, with one frame a minute
START_MINUTE: int = 60
END_MINUTE: int = 110
FRAME_MILLISECONDS: int = 100

##
## === ANIMATION
##


def render_frames(
    conditions: CloudConditions,
) -> list[Image.Image]:
    num_cells_x = round(SCENE_WIDTH / CELL_WIDTH)
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        num_cells_z=round(SCENE_HEIGHT / CELL_WIDTH),
        cell_width=CELL_WIDTH,
    )
    drive = cloud_conditions.make_drive(conditions, atmosphere=atmosphere)
    state = cloud_conditions.start_uneven_air(
        conditions,
        atmosphere=atmosphere,
        num_cells_x=num_cells_x,
        num_cells_y=num_cells_x,
    )
    camera = OrbitCamera(
        target=(0.0, 0.0, 0.4 * SCENE_HEIGHT),
        distance=1.6 * SCENE_WIDTH,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.6,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=3 * NUM_PIXELS_X // 4,
    )
    frames: list[Image.Image] = []
    for minute in range(START_MINUTE, END_MINUTE):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time=60.0 * minute,
            drive=drive,
        )
        cloud_water = condense_water.compute_cloud_water(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        )
        light = render_pictures.render_picture(
            show_grown_clouds.make_quick_scene(
                show_grown_clouds.round_off_sides(
                    cloud_water.astype(numpy.float64),
                    num_edge_cells=round(EDGE_WIDTH / CELL_WIDTH),
                ),
                atmosphere=atmosphere,
                appearance=show_grown_clouds.CloudAppearance(),
            ),
            camera=camera,
            num_passes=NUM_PASSES,
        )
        pixels = numpy.round(255.0 * shine_light.convert_to_colors(light)).astype(numpy.uint8)
        frames.append(Image.fromarray(pixels))
    return frames


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    cloud_types = GALLERY_TYPES if SAVE_TO_GALLERY else tuple(cloud_conditions.CLOUD_TYPES)
    for cloud_type in cloud_types:
        manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}")
        frames = render_frames(cloud_conditions.CLOUD_TYPES[cloud_type])
        frames[0].save(
            OUTPUT_DIR / f"type_{cloud_type}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=FRAME_MILLISECONDS,
            loop=0,  # forever
        )
    manage_log.log_outcome(
        f"saved the animations in {OUTPUT_DIR}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
