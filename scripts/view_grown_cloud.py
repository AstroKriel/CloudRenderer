## { SCRIPT
"""
Open a window on a cloud saved by `grow_cloud.py`; drag to rotate it, scroll to zoom, and press escape to stop.

Run it with `uv run scripts/view_grown_cloud.py datasets/towers_12min.npz`.
"""

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf import view_scenes
from hlidskjalf.scene_types import OrbitCamera
from huginn import manage_log

## local
from cloud_renderer import make_atmospheres, shine_daylight, show_grown_clouds
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === GLOBAL PARAMS
##

NUM_PASSES: int = 400

##
## === PROGRAM MAIN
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Look at a cloud that was grown before.")
    parser.add_argument("file_path", type=Path)
    file_path: Path = parser.parse_args().file_path
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"opening {file_path}; press escape to stop")
    scene = load_scene(file_path)
    viewer = view_scenes.SceneViewer(
        scene,
        camera=OrbitCamera(
            target=(0.0, 0.0, 0.5 * scene.cloud.box.upper_corner[2]),
            distance=7000.0,
            azimuth=0.3,
            elevation=-0.15,
            field_of_view=0.6,
            num_pixels_x=800,
            num_pixels_z=600,
        ),
        num_passes=NUM_PASSES,
        display_fn=shine_daylight.convert_to_colors,
        title=file_path.stem,
    )
    viewer.run()
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
