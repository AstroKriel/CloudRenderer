## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import OrbitCamera
from hlidskjalf.views import view_scenes
from huginn import manage_log

## local
from cloud_renderer import (
    make_atmospheres,
    shine_light,
    show_grown_clouds,
)
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === GLOBAL PARAMS
##

## each picture of the accurate light is noisy, so many are averaged while the mouse rests
NUM_PASSES: int = 400

##
## === COMMAND
##


def load_scene(
    file_path: Path,
) -> TracedCloudScene:
    with numpy.load(file_path) as dataset:
        atmosphere = make_atmospheres.balance_atmosphere(
            theta=dataset["theta"],
            total_water=dataset["total_water"],
            surface_pressure=float(dataset["surface_pressure"]),
            cell_width=float(dataset["cell_width"]),
        )
        return show_grown_clouds.make_scene(
            dataset["cloud_water"],
            atmosphere=atmosphere,
            appearance=show_grown_clouds.CloudAppearance(),
        )


def view_cloud(
    *,
    file_path: Path,
) -> None:
    """Open a window on a cloud that `grow-cloud` saved, and wait until it is closed."""
    manage_log.log_task(f"opening {file_path}; press escape to stop")
    scene = load_scene(file_path)
    viewer = view_scenes.SceneViewer(
        scene,
        camera=OrbitCamera(
            target=(0.0, 0.0, 0.5 * scene.cloud.box.upper_corner[2]),
            distance=7000.0,
            azimuth=0.3,
            elevation=-0.25,
            field_of_view=0.6,
            num_pixels_x=800,
            num_pixels_z=600,
        ),
        num_passes=NUM_PASSES,
        display_fn=shine_light.convert_to_colors,
        title=file_path.stem,
    )
    viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


## } MODULE
