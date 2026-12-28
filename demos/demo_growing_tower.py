## { SCRIPT
"""
Grow a single tower from a warm bubble, and save a figure of what it looks like at three moments, with accurate light.

Run it with `uv run demos/demo_growing_tower.py`; the figure is saved next to it. It takes about a minute. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first; that takes several minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import matplotlib.pyplot as mpl_plot
import numpy

## personal
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.views import render_pictures
from huginn import manage_log

## local
from cloud_renderer import (
    cloud_conditions,
    condense_water,
    move_air,
    shine_light,
    show_grown_clouds,
)

##
## === GLOBAL PARAMS
##

## finer cells, and larger pictures with less noise, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
CELL_WIDTH: float = 40.0 if SAVE_TO_GALLERY else 60.0
NUM_PIXELS_X: int = 400 if SAVE_TO_GALLERY else 300
## each path of light is random, so the noise falls as one over the square root of this
NUM_PATHS: int = 200 if SAVE_TO_GALLERY else 50
SCENE_WIDTH: float = 3600.0
SCENE_HEIGHT: float = 3840.0
PICTURE_MINUTES: tuple[int, ...] = (6, 9, 13)
DOTS_PER_INCH: int = 100
## as a fraction of the width of a panel
LABEL_HEIGHT: float = 0.07
LABEL_MARGIN: float = 0.04

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    num_cells_x = round(SCENE_WIDTH / CELL_WIDTH)
    atmosphere = cloud_conditions.make_atmosphere(
        cloud_conditions.TOWERS,
        num_cells_z=round(SCENE_HEIGHT / CELL_WIDTH),
        cell_width=CELL_WIDTH,
    )
    state = cloud_conditions.start_air(
        cloud_conditions.TOWERS,
        atmosphere=atmosphere,
        num_cells_x=num_cells_x,
        num_cells_y=num_cells_x,
    )
    camera = OrbitCamera(
        target=(0.0, 0.0, 0.5 * SCENE_HEIGHT),
        distance=7000.0,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.5,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=NUM_PIXELS_X,
    )
    panel_inches = NUM_PIXELS_X / DOTS_PER_INCH
    fig, axs = mpl_plot.subplots(
        ncols=len(PICTURE_MINUTES),
        figsize=(len(PICTURE_MINUTES) * panel_inches, panel_inches),
        gridspec_kw={
            "left": 0.0,
            "right": 1.0,
            "bottom": 0.0,
            "top": 1.0,
            "wspace": 0.0,
        },
    )
    for ax, minute in zip(axs, PICTURE_MINUTES, strict=True):
        manage_log.log_task(f"growing a tower until it is {minute} minutes old")
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time=60.0 * minute,
        )
        cloud_water = condense_water.compute_cloud_water(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        )
        light = render_pictures.render_picture(
            show_grown_clouds.make_scene(
                cloud_water.astype(numpy.float64),
                atmosphere=atmosphere,
                appearance=show_grown_clouds.CloudAppearance(),
            ),
            camera=camera,
            num_passes=NUM_PATHS,
        )
        ax.imshow(shine_light.convert_to_colors(light))
        ax.axis("off")
        ax.text(
            LABEL_MARGIN,
            1.0 - LABEL_MARGIN,
            f"{minute} minutes",
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="white",
            fontsize=72.0 * LABEL_HEIGHT * panel_inches,  # there are 72 points in an inch
        )
    figure_path = OUTPUT_DIR / "growing_tower.png"
    fig.savefig(figure_path, dpi=DOTS_PER_INCH)
    mpl_plot.close(fig)
    manage_log.log_outcome(
        f"saved {figure_path}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
