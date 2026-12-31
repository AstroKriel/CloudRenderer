## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray, OrbitalCamera
from huginn import manage_log

## local
from cloud_renderer import (
    check_regions,
    condition_types,
    domain_types,
    prepare_air,
    show_grown_clouds,
    weather_viewer,
)
from cloud_renderer.grow_in_background import BackgroundSimulation, SimulationSettings
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.show_grown_clouds import CloudAppearance
from cloud_renderer.weather_viewer import WeatherViewer

##
## === GLOBAL PARAMS
##

SIMULATION_SETTINGS: SimulationSettings = SimulationSettings(
    ## raise this to fast forward
    playback_multiple=1.0,
)
CLOUD_APPEARANCE: CloudAppearance = CloudAppearance()
## clouds are rounded off over this distance at the sides of the scene, in m
EDGE_WIDTH_M: float = 600.0
## or over this part of the width, if the region is so narrow that this is less
MAX_EDGE_FRACTION: float = 0.25
## a smaller window is quicker to draw, though the light on the clouds takes as long as before
NUM_PIXELS_X: int = 800
NUM_PIXELS_Z: int = 600
## write the view in the top left corner
SHOW_CAMERA_INFO: bool = False

##
## === COMMAND
##


def make_simulation_settings(
    *,
    region_width_m: float | None,
    cell_width_m: float | None,
    playback_multiple: float | None,
) -> SimulationSettings:
    """Change `SIMULATION_SETTINGS` in whatever is not `None`."""
    if playback_multiple is None:
        playback_multiple = SIMULATION_SETTINGS.playback_multiple
    return dataclasses.replace(
        SIMULATION_SETTINGS,
        domain=domain_types.resize_domain(
            SIMULATION_SETTINGS.domain,
            region_width_m=region_width_m,
            cell_width_m=cell_width_m,
        ),
        playback_multiple=playback_multiple,
    )


def make_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    atmosphere: Atmosphere,
) -> MarchedCloudScene:
    return show_grown_clouds.make_marched_scene(
        show_grown_clouds.round_off_sides(
            cloud_water_kg_per_kg,
            domain=atmosphere.domain,
            edge_width_m=min(
                EDGE_WIDTH_M,
                MAX_EDGE_FRACTION * min(atmosphere.domain.extents_m[:2]),
            ),
        ),
        atmosphere=atmosphere,
        cloud_appearance=CLOUD_APPEARANCE,
    )


def view_scene(
    *,
    cloud_type: str,
    changing_weather: bool,
    region_width_m: float | None,
    cell_width_m: float | None,
    playback_multiple: float | None,
    show_performance: bool,
) -> None:
    """Open a window on clouds that keep forming and vanishing by themselves, and wait until it is closed."""
    simulation_settings = make_simulation_settings(
        region_width_m=region_width_m,
        cell_width_m=cell_width_m,
        playback_multiple=playback_multiple,
    )
    manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}; press escape to stop")
    manage_log.log_note(weather_viewer.describe_keys())
    manage_log.log_note("the sky is clear until the first cloud forms, which takes a while")
    cloud_conditions = condition_types.CLOUD_TYPES[cloud_type]
    if changing_weather:
        expected_conditions = (cloud_conditions, *simulation_settings.weather_changes.condition_options)
    else:
        expected_conditions = (cloud_conditions, )
    for distortion in check_regions.describe_all_distortions(expected_conditions,
                                                             domain=simulation_settings.domain):
        manage_log.log_outcome(
            distortion,
            status=manage_log.OutcomeStatus.WARNING,
        )
    atmosphere = prepare_air.make_atmosphere(
        cloud_conditions,
        domain=simulation_settings.domain,
    )
    ## step back for clouds that can grow tall
    cloud_tops_m = [
        check_regions.estimate_cloud_top(_cloud_conditions) for _cloud_conditions in expected_conditions
    ]
    view_height_m = max(4800.0, 0.8 * max(cloud_tops_m))
    ## and for a region that is wider than usual
    width_ratio = max(1.0, simulation_settings.domain.extents_m[0] / SimulationSettings().domain.extents_m[0])
    with BackgroundSimulation(
            cloud_conditions,
            simulation_settings=simulation_settings,
            has_random_weather=changing_weather,
    ) as background_simulation:
        viewer = WeatherViewer(
            make_scene(
                numpy.zeros(simulation_settings.domain.num_cells),
                atmosphere=atmosphere,
            ),
            background_simulation=background_simulation,
            simulation_settings=simulation_settings,
            make_scene_fn=lambda _cloud_frame:
            make_scene(_cloud_frame.cloud_water_kg_per_kg, atmosphere=_cloud_frame.atmosphere),
            orbital_camera=OrbitalCamera(
                target=(0.0, 0.0, 0.4 * view_height_m),
                distance=2.1 * view_height_m * width_ratio,
                azimuth=0.3,
                elevation=-0.25,
                field_of_view=0.6,
                num_pixels_x=NUM_PIXELS_X,
                num_pixels_z=NUM_PIXELS_Z,
            ),
            show_camera_info=SHOW_CAMERA_INFO,
            show_performance=show_performance,
            title=cloud_type.replace("_", " "),
        )
        viewer.run()
    if show_performance:
        for name, value in viewer.describe_performance().items():
            manage_log.log_note(f"{name}: {value}")
    manage_log.log_outcome(
        "closed the window",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


## } MODULE
