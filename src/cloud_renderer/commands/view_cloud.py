## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.views import choose_view
from hlidskjalf.views.choose_view import Views
from hlidskjalf.views.draw_text_boxes import Corners, TextBoxStyle
from hlidskjalf.views.place_window import WindowPlacement
from huginn import manage_log

## local
from cloud_renderer import (
    generate_atmospheres,
    shine_light,
    show_clouds,
)
from cloud_renderer.commands import log_messages
from cloud_renderer.domain_types import Domain
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === GLOBAL PARAMS
##

## each picture of the accurate light is noisy, so many are averaged while the mouse rests
NUM_PASSES: int = 400
## write the view on the picture
SHOW_CAMERA_INFO: bool = False
## how the view is written; a text size of `None` follows the size of the window
TEXT_BOX_STYLE: TextBoxStyle = TextBoxStyle(
    corner=Corners.TopLeft,
    text_size_px=None,
    text_color="black",
    box_color="white",
    box_alpha=0.75,
)
## how large the window is when it opens, and where, relative to the screen
WINDOW_PLACEMENT: WindowPlacement = WindowPlacement(
    screen_fraction=0.5,
    center=(0.5, 0.5),
)

##
## === COMMAND
##


def load_scene(
    file_path: Path,
) -> TracedCloudScene:
    with numpy.load(file_path) as dataset:
        extent_x_m, extent_y_m, extent_z_m = dataset["extents_m"].tolist()
        num_cells_x, num_cells_y, num_cells_z = dataset["cloud_water_kg_per_kg"].shape
        atmosphere = generate_atmospheres.compute_hydrostatic_atmosphere(
            potential_temperature_k=dataset["potential_temperature_k"],
            total_water_kg_per_kg=dataset["total_water_kg_per_kg"],
            surface_pressure_pa=float(dataset["surface_pressure_pa"]),
            domain=Domain(
                extents_m=(extent_x_m, extent_y_m, extent_z_m),
                num_cells=(num_cells_x, num_cells_y, num_cells_z),
            ),
        )
        return show_clouds.create_traced_scene(
            dataset["cloud_water_kg_per_kg"],
            atmosphere=atmosphere,
            cloud_appearance=show_clouds.CloudAppearance(),
        )


def view_cloud(
    *,
    file_path: Path,
) -> None:
    """Open a window on a cloud that `simulate-cloud` saved, and wait until it is closed."""
    manage_log.log_task(f"opening {file_path}")
    log_messages.log_controls()
    scene = load_scene(file_path)
    choose_view.show_scene(
        scene,
        orbital_camera=OrbitalCamera(
            target=(0.0, 0.0, 0.5 * scene.cloud.box.upper_corner[2]),
            distance=1.75 * scene.cloud.box.upper_corner[2],
            azimuth=0.3,
            elevation=-0.25,
            field_of_view=0.6,
            num_pixels_x=800,
            num_pixels_z=600,
        ),
        view=Views.INTERACTIVE,
        output_dir=file_path.parent,  # the window saves nothing
        scene_name=file_path.stem,
        num_passes=NUM_PASSES,
        display_fn=shine_light.convert_to_colors,
        show_camera_info=SHOW_CAMERA_INFO,
        text_box_style=TEXT_BOX_STYLE,
        window_placement=WINDOW_PLACEMENT,
    )
    manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)


## } MODULE
