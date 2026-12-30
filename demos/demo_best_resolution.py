## { SCRIPT
"""
Find the finest cells that this computer can keep up with in the live window, for regions of a few sizes.

Run it with `uv run demos/demo_best_resolution.py`; it takes about five minutes, and gives a `Domain` for each size to copy into `PLAN` in `commands/view_scene.py`. Close other programs first, because they slow it down.
"""

##
## === DEPENDENCIES
##

## stdlib
import time
from dataclasses import dataclass

## third-party
import numpy
from numpy.typing import NDArray
from scipy import ndimage as scipy_ndimage

## personal
from hlidskjalf.scene_types import FloatArray, OrbitCamera
from hlidskjalf.vector_operators import Vector
from hlidskjalf.views import render_pictures
from huginn import manage_log

## local
from cloud_renderer import (
    cloud_conditions,
    make_atmospheres,
    move_air,
    remove_divergence,
)
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.cloud_conditions import CloudConditions
from cloud_renderer.commands import view_scene
from cloud_renderer.domain_types import Domain
from cloud_renderer.grow_in_background import (
    BackgroundClouds,
    CloudFrame,
    GrowthPlan,
)
from cloud_renderer.make_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

CONDITIONS: CloudConditions = cloud_conditions.HEAPS
## the regions to try; every extent must be a whole number of the cells below
REGION_EXTENTS_M: tuple[Vector, ...] = (
    (3200.0, 3200.0, 12_800.0),
    (6400.0, 6400.0, 12_800.0),
    (12_800.0, 12_800.0, 12_800.0),
)
## from coarse to fine; the search in a region stops at the first that is too slow
CELL_WIDTHS_M: tuple[float, ...] = (200.0, 160.0, 128.0, 100.0, 80.0, 64.0, 50.0, 40.0)
## how many times faster than real clouds they should at least change; 20 gives two new pictures per second
MIN_SPEED_UP: float = 20.0
## clouds grow for this long on the coarsest cells, and are then carried over to finer and finer ones
START_TIME_S: float = 90.0 * 60.0
## finer cells make more clouds, and faster ones, which are slower to simulate and draw; give them time to appear
SETTLING_TIME_S: float = 5.0 * 60.0
## the first frames also wait for code to be compiled
NUM_SKIPPED_FRAMES: int = 3
MEASURED_TIME_S: float = 6.0
MIN_MEASURED_FRAMES: int = 3
MAX_WAIT_S: float = 300.0

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Measurement:
    """How fast the live window runs with one number of cells: `speed_up` is how many times faster than real clouds they change."""

    domain: Domain
    speed_up: float
    pictures_per_s: float

    @property
    def is_fast_enough(
        self,
    ) -> bool:
        return self.speed_up >= MIN_SPEED_UP


##
## === COARSE TO FINE
##


def resample_grid(
    values: NDArray[numpy.floating],
    *,
    old_num_cells: tuple[int, int, int],
    new_num_cells: tuple[int, int, int],
    face_axis: int | None = None,
) -> NDArray[numpy.floating]:
    """Interpolate linearly between cell centres, or along `face_axis` between cell faces; the sides are periodic."""
    axis_coordinates: list[FloatArray] = []
    for axis_index in range(3):
        cell_ratio = old_num_cells[axis_index] / new_num_cells[axis_index]
        if axis_index == face_axis:
            num_extra_faces = values.shape[axis_index] - old_num_cells[axis_index]
            offset = 0.0
        else:
            num_extra_faces = 0
            offset = 0.5
        indices = numpy.arange(new_num_cells[axis_index] + num_extra_faces, dtype=numpy.float64)
        axis_coordinates.append(cell_ratio * (indices + offset) - offset)
    ## the ground and the top are not joined
    axis_coordinates[2] = numpy.clip(axis_coordinates[2], 0.0, values.shape[2] - 1.0)
    return numpy.asarray(
        scipy_ndimage.map_coordinates(
            values,
            numpy.meshgrid(*axis_coordinates, indexing="ij"),
            order=1,
            mode="grid-wrap",
        ),
    )


def resample_air(
    state: AirState,
    *,
    old_domain: Domain,
    atmosphere: Atmosphere,
) -> AirState:
    """Carry air over to the cells of `atmosphere`, so that fine cells need not wait for their own first clouds."""
    old_num_cells = old_domain.num_cells
    new_num_cells = atmosphere.domain.num_cells
    x_faces, y_faces, z_faces = (
        resample_grid(
            _faces,
            old_num_cells=old_num_cells,
            new_num_cells=new_num_cells,
            face_axis=_axis_index,
        ) for _axis_index, _faces in enumerate(
            (
                state.velocity_m_per_s.x_faces,
                state.velocity_m_per_s.y_faces,
                state.velocity_m_per_s.z_faces,
            ),
        )
    )
    liquid_theta_k, total_water_kg_per_kg = (
        resample_grid(
            _values,
            old_num_cells=old_num_cells,
            new_num_cells=new_num_cells,
        ) for _values in (state.liquid_theta_k, state.total_water_kg_per_kg)
    )
    return AirState(
        velocity_m_per_s=remove_divergence.remove_divergence(
            Velocity(
                x_faces=x_faces.astype(numpy.float64),
                y_faces=y_faces.astype(numpy.float64),
                z_faces=z_faces.astype(numpy.float64),
            ),
            cell_widths_m=atmosphere.domain.cell_widths_m,
            densities=make_atmospheres.average_densities(atmosphere.densities_kg_per_m3),
        ),
        liquid_theta_k=liquid_theta_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        time_s=state.time_s,
    ).convert_to(cloud_conditions.AIR_NUMBER_TYPE)


##
## === MEASUREMENT
##


def make_domain(
    extents_m: Vector,
    *,
    cell_width_m: float,
) -> Domain:
    num_cells_x, num_cells_y, num_cells_z = (round(_extent_m / cell_width_m) for _extent_m in extents_m)
    return Domain(
        extents_m=extents_m,
        num_cells=(num_cells_x, num_cells_y, num_cells_z),
    )


def grow_clouds(
    state: AirState,
    *,
    atmosphere: Atmosphere,
    growing_time_s: float,
) -> AirState:
    return move_air.advance_until(
        state,
        atmosphere=atmosphere,
        end_time_s=state.time_s + growing_time_s,
        drive=cloud_conditions.make_drive(CONDITIONS, atmosphere=atmosphere),
    )


def wait_for_frame(
    clouds: BackgroundClouds,
) -> CloudFrame:
    stop_s = time.perf_counter() + MAX_WAIT_S
    while time.perf_counter() < stop_s:
        frame = clouds.take_frame()
        if frame is not None:
            return frame
        time.sleep(0.01)
    raise TimeoutError(f"no clouds arrived within {MAX_WAIT_S:.0f} s; use wider cells.")


def measure_speed(
    start_state: AirState,
    *,
    atmosphere: Atmosphere,
    camera: OrbitCamera,
) -> Measurement:
    """Grow and draw clouds as `view-scene` does, both at once, and count the pictures; only the window itself is left out."""
    plan = GrowthPlan(domain=atmosphere.domain)
    with BackgroundClouds(CONDITIONS, plan=plan, start_state=start_state) as clouds:

        def draw_next_picture() -> None:
            frame = wait_for_frame(clouds)
            render_pictures.render_picture(
                view_scene.make_scene(frame.cloud_water_kg_per_kg, atmosphere=atmosphere),
                camera=camera,
                num_passes=1,
            )

        for _ in range(NUM_SKIPPED_FRAMES):
            draw_next_picture()
        num_pictures = 0
        elapsed_s = 0.0
        start_s = time.perf_counter()
        while elapsed_s < MEASURED_TIME_S or num_pictures < MIN_MEASURED_FRAMES:
            draw_next_picture()
            num_pictures += 1
            elapsed_s = time.perf_counter() - start_s
    pictures_per_s = num_pictures / elapsed_s
    return Measurement(
        domain=atmosphere.domain,
        speed_up=pictures_per_s * plan.played_frame_time_s,
        pictures_per_s=pictures_per_s,
    )


def find_finest_cells(
    extents_m: Vector,
    *,
    camera: OrbitCamera,
) -> Measurement | None:
    """Try finer and finer cells until the window falls behind; return the last that kept up, or `None` if none did."""
    domain = make_domain(extents_m, cell_width_m=CELL_WIDTHS_M[0])
    atmosphere = cloud_conditions.make_atmosphere(CONDITIONS, domain=domain)
    state = grow_clouds(
        cloud_conditions.start_uneven_air(CONDITIONS, atmosphere=atmosphere),
        atmosphere=atmosphere,
        growing_time_s=START_TIME_S,
    )
    finest_measurement: Measurement | None = None
    for cell_width_m in CELL_WIDTHS_M:
        old_domain = atmosphere.domain
        domain = make_domain(extents_m, cell_width_m=cell_width_m)
        atmosphere = cloud_conditions.make_atmosphere(CONDITIONS, domain=domain)
        state = grow_clouds(
            resample_air(
                state,
                old_domain=old_domain,
                atmosphere=atmosphere,
            ),
            atmosphere=atmosphere,
            growing_time_s=SETTLING_TIME_S,
        )
        measurement = measure_speed(
            state,
            atmosphere=atmosphere,
            camera=camera,
        )
        manage_log.log_note(
            f"cells of {cell_width_m:.0f} m: {measurement.speed_up:.0f} times faster than real clouds,"
            f" {measurement.pictures_per_s:.1f} pictures per second",
        )
        if not measurement.is_fast_enough:
            break
        finest_measurement = measurement
    return finest_measurement


##
## === PROGRAM MAIN
##


def main() -> None:
    manage_log.set_log_file_path(log_file_path=None)
    camera = view_scene.make_camera((CONDITIONS, ))
    for extents_m in REGION_EXTENTS_M:
        region = " x ".join(f"{_extent_m / 1000.0:g}" for _extent_m in extents_m) + " km"
        manage_log.log_task(f"trying a region of {region}")
        measurement = find_finest_cells(extents_m, camera=camera)
        if measurement is None:
            manage_log.log_outcome(
                f"{region} is too large for this computer, even with cells of {CELL_WIDTHS_M[0]:.0f} m",
                status=manage_log.OutcomeStatus.WARNING,
            )
        else:
            manage_log.log_outcome(
                f"best for {region}: Domain(extents_m={measurement.domain.extents_m},"
                f" num_cells={measurement.domain.num_cells})",
                status=manage_log.OutcomeStatus.SUCCESS,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
