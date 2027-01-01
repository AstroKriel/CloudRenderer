## { SCRIPT
"""
Show why clouds are white, and how to render that quickly: shape a cloud from random noise, and render it with two methods, one per row of the figure.

- Path traced: follow random paths of light. Its parameter is the most times that light may scatter: once leaves the cloud almost black, and many times turn it white. The answer is right, but each picture needs many paths per pixel (`NUM_PATHS`), or it is noisy.
- Summed octaves: march along each ray once, and add up several versions, called octaves, of the light that scatters once. Every octave is the same calculation of a single scattering, but for each next one the cloud lets more of the light in, the droplets spread it more evenly, and it counts for less. No octave stands for a number of scatterings. This approximates light that scatters many times, as in Wrenninge, Kulla & Lundqvist (2013), ACM SIGGRAPH 2013 Talks, doi:10.1145/2504459.2504518. Its parameter is the number of octaves. More of them brighten the cloud until it stops changing, at about 16. It is then as bright as the path-traced one on average, but shaded differently. Light from the sky is added in every frame, which is why one octave looks blue.

Each frame shows how long it took to render, without the time to prepare the cloud. The time for path tracing grows with `NUM_PATHS`: 25 here, which is quick but noisy, and 64 in `gallery/`. More than 100 scatterings change the cloud and the time very little.

Add numbers to `SCATTERING_COUNTS` or `OCTAVE_COUNTS` to add frames. Run it with `uv run demos/demo_rendered_noise.py`; the figure is saved next to it. It takes about half a minute. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first; that takes two or three minutes.
"""

##
## === DEPENDENCIES
##

## stdlib
import time

from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import (
    FloatArray,
    OrbitalCamera,
    Scene,
)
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
    generate_noise_clouds,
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
## path tracing: the most times that light may scatter; each number adds a frame to the first row
SCATTERING_COUNTS: tuple[int, ...] = (1, 10, 100)
## summed octaves: how many versions of the light that scatters once are summed; each number adds a frame to the
## second row
OCTAVE_COUNTS: tuple[int, ...] = (1, 4, 16)
NUM_PIXELS_X: int = 800 if SAVE_TO_GALLERY else 480
## random paths per pixel; the Monte Carlo noise falls as one over the square root of this
NUM_PATHS: int = 64 if SAVE_TO_GALLERY else 25
## rays per pixel for the summed octaves, which have no such noise; they only smooth the edges
NUM_MARCHES: int = 4
NUM_PIXELS_Z: int = 3 * NUM_PIXELS_X // 4
## a thin white gap shows that the frames are separate; they fill the rest of the figure
PANEL_GAP_PT: float = 4.0
CM_PER_PT: float = 2.54 / 72.0
LABEL_SIZE_PT: float = 11.0
## wider than a page, so that the labels take up little of each frame
LAYOUT: style_figure.FigureLayout = style_figure.FigureLayout(
    figure_width=style_figure.FigureWidth(max_width_cm=26.0),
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


def render_frame(
    *,
    scene: Scene,
    orbital_camera: OrbitalCamera,
    num_passes: int,
) -> tuple[FloatArray, float]:
    """Render a frame; return its colours, and how many seconds it took."""
    ## the first pass also prepares the cloud and compiles the code, so it is not timed
    render_pictures.render_picture(scene, orbital_camera=orbital_camera)
    start_time_s = time.perf_counter()
    light = render_pictures.render_picture(
        scene,
        orbital_camera=orbital_camera,
        num_passes=num_passes,
    )
    render_time_s = time.perf_counter() - start_time_s
    return numpy.clip(shine_light.convert_to_colors(light), 0.0, 1.0), render_time_s


def draw_frame(
    *,
    panel: manage_figure.Panel,
    label: str,
    method: str,
    scene: Scene,
    orbital_camera: OrbitalCamera,
    num_passes: int,
) -> None:
    """Render a frame and draw it on a panel, with its label at the top and its render time at the bottom; the terminal names the `method`."""
    manage_log.log_task(f"rendering cloud ({method})")
    colors, render_time_s = render_frame(
        scene=scene,
        orbital_camera=orbital_camera,
        num_passes=num_passes,
    )
    manage_log.log_outcome(f"rendered cloud ({method})", status=manage_log.OutcomeStatus.SUCCESS)
    if render_time_s >= 10.0:
        render_time_text = f"{render_time_s:.0f}"
    else:
        render_time_text = f"{render_time_s:.1f}"
    panel.imshow(colors)
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.04,
        y_pos_fraction=0.96,
        label=label,
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Top,
        text_size_pt=LABEL_SIZE_PT,
        text_color="white",
    )
    annotate_panel.add_text(
        panel=panel,
        x_pos_fraction=0.04,
        y_pos_fraction=0.04,
        label=f"rendered in {render_time_text} s",
        x_alignment=box_positions.Positions.Side.Left,
        y_alignment=box_positions.Positions.Side.Bottom,
        text_size_pt=LABEL_SIZE_PT,
        text_color="black",
    )


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task("generating cloud from noise")
    cloud = generate_noise_clouds.generate_cumulus(
        cumulus_shape=generate_noise_clouds.CumulusShape(),
        cell_width_m=15.0,
        seed=3,
    )
    manage_log.log_outcome("generated cloud from noise", status=manage_log.OutcomeStatus.SUCCESS)
    orbital_camera = OrbitalCamera(
        target=(0.0, 0.0, 1200.0),  # above the middle of the cloud, to leave room for the labels
        distance=4200.0,
        azimuth=0.3,
        elevation=-0.25,
        field_of_view=0.45,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=NUM_PIXELS_Z,
    )
    num_cols = max(len(SCATTERING_COUNTS), len(OCTAVE_COUNTS))
    figure, panel_grid = manage_figure.create_figure_grid(
        num_panel_rows=2,
        num_panel_cols=num_cols,
        figure_layout=LAYOUT,
        panel_aspect_ratio=NUM_PIXELS_X / NUM_PIXELS_Z,
        panel_row_gap_pt=PANEL_GAP_PT,
        panel_col_gap_pt=PANEL_GAP_PT,
    )
    ## this also hides the panels that are left over when one row is shorter
    for panel_row in panel_grid:
        for panel in panel_row:
            panel.axis("off")
    for panel, max_scatterings in zip(panel_grid[0], SCATTERING_COUNTS, strict=False):
        if max_scatterings == 1:
            scatterings_text = "1 scattering"
        else:
            scatterings_text = f"up to {max_scatterings} scatterings"
        draw_frame(
            panel=panel,
            label=f"path traced: {scatterings_text}",
            method=f"path traced, {scatterings_text}",
            scene=traced_cloud.TracedCloudScene(cloud, max_scatterings=max_scatterings),
            orbital_camera=orbital_camera,
            num_passes=NUM_PATHS,
        )
    for panel, num_octaves in zip(panel_grid[1], OCTAVE_COUNTS, strict=False):
        draw_frame(
            panel=panel,
            label=f"summed octaves: {num_octaves}",
            method=f"summed octaves, {num_octaves}",
            scene=marched_cloud.MarchedCloudScene(
                cloud,
                num_octaves=num_octaves,
                has_skylight=True,
            ),
            orbital_camera=orbital_camera,
            num_passes=NUM_MARCHES,
        )
    ## one pixel of the figure for each pixel of a frame
    gaps_width_cm = (num_cols - 1) * PANEL_GAP_PT * CM_PER_PT
    manage_figure.save_and_close_figure(
        figure=figure,
        figure_path=OUTPUT_DIR / "rendered_noise.png",
        pixels_per_cm=num_cols * NUM_PIXELS_X / (LAYOUT.figure_width.width_cm - gaps_width_cm),
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
