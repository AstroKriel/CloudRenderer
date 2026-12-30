## { SCRIPT
"""
Shape a cloud from random noise, and render it with single scattering, with approximated multiple scattering, and with path-traced multiple scattering; the three frames are saved side by side in one figure.

The cloud is not simulated. Single scattering leaves it almost black, so its white comes from multiple scattering. The approximation sums weaker and softer copies of the single scattering (Wrenninge, Kulla, and Lundqvist, 2013); path tracing follows random paths of light instead. Both also include the light from the sky and the ground, which the first frame leaves out.

Run it with `uv run demos/demo_rendered_noise.py`; the figure is saved next to it. It takes about a minute. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first; that takes several minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import OrbitCamera, Scene
from hlidskjalf.views import render_pictures
from huginn import manage_log
from saga import (
    annotate_panel,
    box_positions,
    manage_figure,
    style_figure,
)

## local
from cloud_renderer import (
    make_noise_clouds,
    marched_cloud,
    shine_light,
    traced_cloud,
)

##
## === GLOBAL PARAMS
##

## larger frames with less Monte Carlo noise, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
NUM_PIXELS_X: int = 640 if SAVE_TO_GALLERY else 480
## random paths per pixel; the Monte Carlo noise falls as one over the square root of this
NUM_PATHS: int = 400 if SAVE_TO_GALLERY else 100
NUM_PIXELS_Z: int = 3 * NUM_PIXELS_X // 4
## a thin white gap shows that the frames are separate; they fill the rest of the figure
PANEL_GAP_PT: float = 4.0
LAYOUT: style_figure.FigureLayout = style_figure.FigureLayout(
    figure_padding=style_figure.FigurePadding(
        left_pt=0.0,
        right_pt=0.0,
        bottom_pt=0.0,
        top_pt=0.0,
    ),
)

##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    cloud = make_noise_clouds.make_cumulus(
        shape=make_noise_clouds.CumulusShape(),
        cell_width_m=15.0,
        seed=3,
    )
    camera = OrbitCamera(
        target=(0.0, 0.0, 1320.0),  # above the middle of the cloud, to leave room for the labels
        distance=4200.0,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.45,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=NUM_PIXELS_Z,
    )
    renders: list[tuple[str, Scene, int]] = [
        ("single scattering", marched_cloud.MarchedCloudScene(cloud), 4),
        (
            "multiple scattering,\napproximated",
            marched_cloud.MarchedCloudScene(
                cloud,
                num_octaves=8,
                has_skylight=True,
            ),
            4,
        ),
        ("multiple scattering,\npath traced", traced_cloud.TracedCloudScene(cloud), NUM_PATHS),
    ]
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_cols=len(renders),
        figure_layout=LAYOUT,
        panel_aspect_ratio=NUM_PIXELS_X / NUM_PIXELS_Z,
        panel_col_gap_pt=PANEL_GAP_PT,
    )
    for panel, (label, scene, num_passes) in zip(panel_grid[0], renders, strict=True):
        manage_log.log_task(f"rendering the cloud: {' '.join(label.split())}")
        light = render_pictures.render_picture(
            scene,
            camera=camera,
            num_passes=num_passes,
        )
        panel.imshow(numpy.clip(shine_light.convert_to_colors(light), 0.0, 1.0))
        panel.axis("off")
        annotate_panel.add_text(
            panel=panel,
            x_pos_fraction=0.04,
            y_pos_fraction=0.96,
            label=label,
            x_alignment=box_positions.Positions.Side.Left,
            y_alignment=box_positions.Positions.Side.Top,
            text_size_pt=11.0,
            text_color="white",
        )
    ## one pixel of the figure for each pixel of a frame
    frame_width_cm = (LAYOUT.figure_width.width_cm - (len(renders) - 1) * PANEL_GAP_PT * 2.54 / 72.0) / len(renders)
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=OUTPUT_DIR / "rendered_noise.png",
        pixels_per_cm=NUM_PIXELS_X / frame_width_cm,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
