## { SCRIPT
"""
Let a landscape and its clouds roll past, with clouds that form more often over some places than over others, and save an animation of it.

Run it with `uv run demos/demo_rolling_scene.py`; the animation is saved next to it. It takes several minutes, and says how far along it is. To make the one in `gallery/`, set `SAVE_TO_GALLERY` first; that takes longer. To watch it live instead, use `uv run cloud_renderer view-rolling-scene`.
"""

##
## === DEPENDENCIES
##

## stdlib
from pathlib import Path

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray, OrbitalCamera
from hlidskjalf.views import render_pictures
from huginn import manage_log

## local
from cloud_renderer import (
    condense_water,
    condition_types,
    heat_ground,
    move_air,
    prepare_air,
    shine_light,
    show_rolling_scenes,
)
from cloud_renderer.air_types import FlowFields
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.cloud_types import Lighting
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.heat_ground import LandscapeHeating
from cloud_renderer.rolling_domain_types import RollingDomain
from cloud_renderer.show_grown_clouds import CloudAppearance
from cloud_renderer.show_rolling_scenes import RollingSceneAppearance

##
## === GLOBAL PARAMS
##

## larger pictures with smoother edges, for the gallery
SAVE_TO_GALLERY: bool = False
OUTPUT_DIR: Path = Path(__file__).parent.parent / "gallery" if SAVE_TO_GALLERY else Path(__file__).parent
CLOUD_CONDITIONS: condition_types.CloudConditions = condition_types.CUMULUS_MEDIOCRIS
ROLLING_DOMAIN: RollingDomain = RollingDomain(
    view_domain=Domain(
        extents_m=(12_800.0, 6400.0, 12_800.0),
        num_cells=(128, 64, 128),
    ),
)
ROLLING_SCENE_APPEARANCE: RollingSceneAppearance = RollingSceneAppearance(
    ## looking down, only the horizon is behind the clouds, so make it bluer than usual for them to stand out
    cloud_appearance=CloudAppearance(lighting=Lighting(horizon_color=(0.25, 0.45, 0.78))),
)
## the landscape that is drawn also warms the air, in the light that it is drawn in
LANDSCAPE_HEATING: LandscapeHeating = LandscapeHeating(
    landscape=ROLLING_SCENE_APPEARANCE.landscape,
    light_direction=ROLLING_SCENE_APPEARANCE.cloud_appearance.lighting.light_direction,
    rolling_domain=ROLLING_DOMAIN,
)
## the ground needs about an hour to make the first clouds
NUM_START_MINUTES: int = 90
FRAME_TIME_S: float = 40.0
NUM_FRAMES: int = 90
PLAYBACK_FRAME_TIME_S: float = 0.1  # in the saved animation
NUM_PIXELS_X: int = 640 if SAVE_TO_GALLERY else 480
NUM_PASSES: int = 4 if SAVE_TO_GALLERY else 1
ORBITAL_CAMERA: OrbitalCamera = OrbitalCamera(
    ## far enough back to see the ice clouds, about 10 km up
    target=(0.0, 0.0, 5100.0),
    distance=33_000.0,
    azimuth=0.42,
    elevation=0.12,
    field_of_view=0.45,
    num_pixels_x=NUM_PIXELS_X,
    num_pixels_z=7 * NUM_PIXELS_X // 8,
)

##
## === ANIMATION
##


def advance_rolling_air(
    flow_fields: FlowFields,
    *,
    atmosphere: Atmosphere,
    forcing: Forcing,
    end_time_s: float,
) -> FlowFields:
    """Let the air roll along until `end_time_s`, above the ground as it is now; keep each step to `FRAME_TIME_S`."""
    return move_air.advance_until(
        flow_fields,
        atmosphere=atmosphere,
        end_time_s=end_time_s,
        forcing=heat_ground.generate_heat_from_landscape(
            forcing,
            landscape_heating=LANDSCAPE_HEATING,
            domain=ROLLING_DOMAIN.air_domain,
            sim_time_s=flow_fields.sim_time_s,
        ),
    )


def render_pictures_over_time() -> list[FloatArray]:
    start_time_s = 60.0 * NUM_START_MINUTES
    atmosphere = prepare_air.generate_atmosphere(CLOUD_CONDITIONS, domain=ROLLING_DOMAIN.air_domain)
    forcing = prepare_air.create_forcing(CLOUD_CONDITIONS, atmosphere=atmosphere)
    flow_fields = prepare_air.generate_perturbed_air(CLOUD_CONDITIONS, atmosphere=atmosphere)
    manage_log.log_task(f"simulating {NUM_START_MINUTES} minutes (simulation time) before the first frame")
    with manage_log.show_progress(
        "simulating",
        total=NUM_START_MINUTES,
        unit="minutes (simulation time)",
    ) as progress_bar:
        while flow_fields.sim_time_s < start_time_s:
            flow_fields = advance_rolling_air(
                flow_fields,
                atmosphere=atmosphere,
                forcing=forcing,
                end_time_s=min(flow_fields.sim_time_s + FRAME_TIME_S, start_time_s),
            )
            progress_bar.update(flow_fields.sim_time_s / 60.0)
    manage_log.log_outcome(
        f"simulated {NUM_START_MINUTES} minutes (simulation time)",
        status=manage_log.OutcomeStatus.SUCCESS,
    )
    manage_log.log_task(f"rendering {NUM_FRAMES} frames (every {FRAME_TIME_S:.0f} seconds, simulation time)")
    pictures: list[FloatArray] = []
    with manage_log.show_progress(
        "rendering",
        total=NUM_FRAMES,
        unit="frames",
    ) as progress_bar:
        for frame_index in range(NUM_FRAMES):
            flow_fields = advance_rolling_air(
                flow_fields,
                atmosphere=atmosphere,
                forcing=forcing,
                end_time_s=start_time_s + FRAME_TIME_S * frame_index,
            )
            cloud_water_kg_per_kg = condense_water.compute_cloud_water(
                liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
                total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
                atmosphere=atmosphere,
            )
            light = render_pictures.render_picture(
                show_rolling_scenes.create_rolling_scene(
                    cloud_water_kg_per_kg.astype(numpy.float64),
                    rolling_domain=ROLLING_DOMAIN,
                    sim_time_s=flow_fields.sim_time_s,
                    atmosphere=atmosphere,
                    rolling_scene_appearance=ROLLING_SCENE_APPEARANCE,
                ),
                orbital_camera=ORBITAL_CAMERA,
                num_passes=NUM_PASSES,
            )
            pictures.append(shine_light.convert_to_colors(light))
            progress_bar.update(len(pictures))
    manage_log.log_outcome(f"rendered {NUM_FRAMES} frames", status=manage_log.OutcomeStatus.SUCCESS)
    return pictures


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    file_path = OUTPUT_DIR / "rolling_scene.gif"
    manage_log.log_note("watch it live with `uv run cloud_renderer view-rolling-scene`")
    manage_log.log_note(
        f"domain length: {ROLLING_DOMAIN.air_domain.extents_m[0]:.0f} m,"
        f" with {ROLLING_DOMAIN.view_domain.extents_m[0]:.0f} m in view",
    )
    pictures = render_pictures_over_time()
    manage_log.log_task("saving animation")
    render_pictures.save_animation(
        pictures,
        file_path=file_path,
        num_seconds=PLAYBACK_FRAME_TIME_S * NUM_FRAMES,
    )
    manage_log.log_outcome(
        "saved animation",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={"file": file_path},
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
