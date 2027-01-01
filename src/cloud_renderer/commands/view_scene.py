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
from hlidskjalf.views.draw_text_boxes import Corners, TextBoxStyle
from hlidskjalf.views.place_window import WindowPlacement
from huginn import manage_log

## local
from cloud_renderer import (
    check_regions,
    condition_types,
    domain_types,
    prepare_air,
    show_clouds,
    weather_viewer,
)
from cloud_renderer.commands import log_messages, performance_files
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.show_clouds import CloudAppearance
from cloud_renderer.simulate_clouds import CloudSimulation, SimulationSettings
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
## how many pixels are drawn, whatever the size of the window; fewer are quicker, though the light on the clouds takes as long as before
NUM_PIXELS_X: int = 800
NUM_PIXELS_Z: int = 600
## write the view on the picture
SHOW_CAMERA_INFO: bool = False
## how the performance and the view are written; a text size of `None` follows the size of the window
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


def create_simulation_settings(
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


def create_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    atmosphere: Atmosphere,
) -> MarchedCloudScene:
    return show_clouds.create_marched_scene(
        show_clouds.round_off_sides(
            cloud_water_kg_per_kg,
            domain=atmosphere.domain,
            edge_width_m=min(EDGE_WIDTH_M, MAX_EDGE_FRACTION * min(atmosphere.domain.extents_m[:2])),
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
    simulation_settings = create_simulation_settings(
        region_width_m=region_width_m,
        cell_width_m=cell_width_m,
        playback_multiple=playback_multiple,
    )
    manage_log.log_task(f"simulating cloud system: {cloud_type.replace('_', ' ')}")
    log_messages.log_controls(weather_viewer.describe_keys())
    cloud_conditions = condition_types.CLOUD_TYPES[cloud_type]
    if changing_weather:
        expected_conditions = (cloud_conditions, *simulation_settings.weather_pattern.condition_options)
    else:
        expected_conditions = (cloud_conditions, )
    log_messages.log_distortions(
        check_regions.describe_all_distortions(
            expected_conditions,
            domain=simulation_settings.domain,
            width_fix=f"--region-width-m {check_regions.compute_min_region_width(simulation_settings.domain)}",
            height_fix="raise the height in `SIMULATION_SETTINGS`, in view_scene.py",
        ),
    )
    atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=simulation_settings.domain)
    ## step back for clouds that can grow tall
    cloud_tops_m = [
        check_regions.estimate_cloud_top(_cloud_conditions) for _cloud_conditions in expected_conditions
    ]
    view_height_m = max(4800.0, 0.8 * max(cloud_tops_m))
    ## and for a region that is wider than usual
    width_ratio = max(1.0, simulation_settings.domain.extents_m[0] / SimulationSettings().domain.extents_m[0])
    if show_performance:
        performance_file_path = performance_files.create_performance_path(
            run_type="scene",
            cloud_type=cloud_type,
            changing_weather=changing_weather,
            simulation_settings=simulation_settings,
        )
    else:
        performance_file_path = None
    with CloudSimulation(
        cloud_conditions,
        simulation_settings=simulation_settings,
        has_random_weather=changing_weather,
    ) as cloud_simulation:
        viewer = WeatherViewer(
            create_scene(numpy.zeros(simulation_settings.domain.num_cells), atmosphere=atmosphere),
            cloud_simulation=cloud_simulation,
            simulation_settings=simulation_settings,
            create_scene_fn=lambda _cloud_frame:
            create_scene(_cloud_frame.cloud_water_kg_per_kg, atmosphere=_cloud_frame.atmosphere),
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
            text_box_style=TEXT_BOX_STYLE,
            window_placement=WINDOW_PLACEMENT,
            show_performance=show_performance,
            performance_file_path=performance_file_path,
            title=cloud_type.replace("_", " "),
        )
        viewer.run()
    if performance_file_path is not None:
        performance_files.log_performance(
            values=viewer.describe_performance(),
            file_path=performance_file_path,
        )
    manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)


## } MODULE
