## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math

## third-party
import numpy

## personal
from hlidskjalf.scene_types import OrbitalCamera
from hlidskjalf.views.draw_text_boxes import Corners, TextBoxStyle
from hlidskjalf.views.place_window import WindowPlacement
from huginn import manage_log

## local
from cloud_renderer import (
    check_regions,
    condition_types,
    domain_types,
    prepare_air,
    rolling_domain_types,
    show_rolling_scenes,
    weather_viewer,
)
from cloud_renderer.cloud_types import Lighting
from cloud_renderer.commands import log_messages, performance_files
from cloud_renderer.domain_types import Domain
from cloud_renderer.heat_ground import LandscapeHeating
from cloud_renderer.rolling_domain_types import RollingDomain
from cloud_renderer.show_clouds import CloudAppearance
from cloud_renderer.show_rolling_scenes import RollingSceneAppearance
from cloud_renderer.simulate_clouds import CloudSimulation, SimulationSettings
from cloud_renderer.weather_viewer import WeatherViewer

##
## === GLOBAL PARAMS
##

ROLLING_DOMAIN: RollingDomain = RollingDomain(
    view_domain=Domain(
        extents_m=(9600.0, 4800.0, 12_800.0),
        num_cells=(96, 48, 128),
    ),
)
ROLLING_SCENE_APPEARANCE: RollingSceneAppearance = RollingSceneAppearance(
    ## looking down, only the horizon is behind the clouds, so make it bluer than usual for them to stand out
    cloud_appearance=CloudAppearance(lighting=Lighting(horizon_color=(0.25, 0.45, 0.78))),
)
SIMULATION_SETTINGS: SimulationSettings = SimulationSettings(
    domain=ROLLING_DOMAIN.air_domain,
    ## with the multiple below, this asks for 10 pictures per second
    frame_time_s=3.0,
    real_time_multiple=30.0,
    ## raise this to fast forward
    playback_multiple=1.0,
    ## the landscape that is drawn, in the light that it is drawn in
    landscape_heating=LandscapeHeating(
        landscape=ROLLING_SCENE_APPEARANCE.landscape,
        light_direction=ROLLING_SCENE_APPEARANCE.cloud_appearance.lighting.light_direction,
        rolling_domain=ROLLING_DOMAIN,
    ),
)
## clouds fade near a side over no more than this part of the distance to the other side
MAX_FADE_FRACTION: float = 0.25
## how many pixels are drawn, whatever the size of the window; fewer than in `view-scene`, because a landscape takes longer to draw than clouds
NUM_PIXELS_X: int = 560
NUM_PIXELS_Z: int = 480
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


def create_rolling_domain(
    *,
    region_width_m: float | None,
    cell_width_m: float | None,
) -> RollingDomain:
    """Change `ROLLING_DOMAIN` in whatever is not `None`; the ghost zone grows to a whole number of cells."""
    view_domain = domain_types.resize_domain(
        ROLLING_DOMAIN.view_domain,
        region_width_m=region_width_m,
        cell_width_m=cell_width_m,
    )
    cell_width_x_m = view_domain.cell_widths_m[0]
    ## less than a thousandth of a cell is a rounding error, not another cell
    num_ghost_cells = math.ceil(ROLLING_DOMAIN.ghost_length_m / cell_width_x_m - 1e-3)
    return dataclasses.replace(
        ROLLING_DOMAIN,
        view_domain=view_domain,
        ghost_length_m=num_ghost_cells * cell_width_x_m,
    )


def create_simulation_settings(
    rolling_domain: RollingDomain,
    *,
    playback_multiple: float | None,
) -> SimulationSettings:
    """Let `SIMULATION_SETTINGS` simulate the air of `rolling_domain`, at its own pace if `playback_multiple` is `None`."""
    if playback_multiple is None:
        playback_multiple = SIMULATION_SETTINGS.playback_multiple
    if SIMULATION_SETTINGS.landscape_heating is None:
        landscape_heating = None
    else:
        landscape_heating = dataclasses.replace(
            SIMULATION_SETTINGS.landscape_heating,
            rolling_domain=rolling_domain,
        )
    return dataclasses.replace(
        SIMULATION_SETTINGS,
        domain=rolling_domain.air_domain,
        playback_multiple=playback_multiple,
        landscape_heating=landscape_heating,
    )


def create_rolling_scene_appearance(
    rolling_domain: RollingDomain,
) -> RollingSceneAppearance:
    """Let clouds fade over a shorter distance than `ROLLING_SCENE_APPEARANCE` says if `rolling_domain` is too short or narrow for it."""
    extent_x_m, extent_y_m, _ = rolling_domain.view_domain.extents_m
    return dataclasses.replace(
        ROLLING_SCENE_APPEARANCE,
        end_fade_width_m=min(ROLLING_SCENE_APPEARANCE.end_fade_width_m, MAX_FADE_FRACTION * extent_x_m),
        side_fade_width_m=min(ROLLING_SCENE_APPEARANCE.side_fade_width_m, MAX_FADE_FRACTION * extent_y_m),
    )


def create_orbital_camera(
    rolling_domain: RollingDomain,
) -> OrbitalCamera:
    """Step far enough back to see the ice clouds, about 10 km up, however short the view is."""
    return OrbitalCamera(
        target=(0.0, 0.0, 5100.0),
        distance=3.2 * max(rolling_domain.view_domain.extents_m[0], ROLLING_DOMAIN.view_domain.extents_m[0]),
        azimuth=0.42,
        elevation=0.12,
        field_of_view=0.45,
        num_pixels_x=NUM_PIXELS_X,
        num_pixels_z=NUM_PIXELS_Z,
    )


def view_rolling_scene(
    *,
    cloud_type: str,
    changing_weather: bool,
    region_width_m: float | None,
    cell_width_m: float | None,
    playback_multiple: float | None,
    show_performance: bool,
) -> None:
    """Open a window on clouds that pass by above a landscape without end, and wait until it is closed."""
    rolling_domain = create_rolling_domain(
        region_width_m=region_width_m,
        cell_width_m=cell_width_m,
    )
    simulation_settings = create_simulation_settings(rolling_domain, playback_multiple=playback_multiple)
    rolling_scene_appearance = create_rolling_scene_appearance(rolling_domain)
    manage_log.log_task(f"simulating cloud system: {cloud_type.replace('_', ' ')}")
    log_messages.log_controls(weather_viewer.describe_keys())
    cloud_conditions = condition_types.CLOUD_TYPES[cloud_type]
    if changing_weather:
        expected_conditions = (cloud_conditions, *simulation_settings.weather_pattern.condition_options)
    else:
        expected_conditions = (cloud_conditions, )
    ## the part in view may be narrower than the ring, but the air only feels the ring
    distortions = [
        *check_regions.describe_all_distortions(
            expected_conditions,
            domain=simulation_settings.domain,
            width_fix=f"--region-width-m {check_regions.compute_min_region_width(rolling_domain.view_domain)}",
            height_fix="raise the height in `ROLLING_DOMAIN`, in view_rolling_scene.py",
        ),
        *rolling_domain_types.describe_repetition(rolling_domain),
    ]
    log_messages.log_distortions(distortions)
    atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=simulation_settings.domain)
    if show_performance:
        performance_file_path = performance_files.create_performance_path(
            run_type="rolling_scene",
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
            show_rolling_scenes.create_rolling_scene(
                numpy.zeros(simulation_settings.domain.num_cells),
                rolling_domain=rolling_domain,
                sim_time_s=0.0,
                atmosphere=atmosphere,
                rolling_scene_appearance=rolling_scene_appearance,
            ),
            cloud_simulation=cloud_simulation,
            simulation_settings=simulation_settings,
            create_scene_fn=lambda _cloud_frame: show_rolling_scenes.create_rolling_scene(
                _cloud_frame.cloud_water_kg_per_kg,
                rolling_domain=rolling_domain,
                sim_time_s=_cloud_frame.sim_time_s,
                atmosphere=_cloud_frame.atmosphere,
                rolling_scene_appearance=rolling_scene_appearance,
            ),
            orbital_camera=create_orbital_camera(rolling_domain),
            show_camera_info=SHOW_CAMERA_INFO,
            text_box_style=TEXT_BOX_STYLE,
            window_placement=WINDOW_PLACEMENT,
            show_performance=show_performance,
            performance_file_path=performance_file_path,
            title=f"{cloud_type.replace('_', ' ')} rolling past",
        )
        viewer.run()
    if performance_file_path is not None:
        performance_files.log_performance(
            values=viewer.describe_performance(),
            file_path=performance_file_path,
        )
    manage_log.log_outcome("window closed", status=manage_log.OutcomeStatus.SUCCESS)


## } MODULE
