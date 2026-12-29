## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## third-party
import numba

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import (
    carry_fields,
    combine_grids,
    condense_water,
    drive_air,
    remove_divergence,
)
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.drive_air import Drive
from cloud_renderer.grid_types import AirArray
from cloud_renderer.make_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

## the fraction of a cell that air may cross in one step
COURANT_NUMBER: float = 0.4
## even slow air bobs up and down, about once in seven minutes; steps of 15 s or more add energy to that
MAX_TIME_STEP: float = 10.0  # s

##
## === RATES OF CHANGE
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _add_lift(
    z_rates: AirArray,
    buoyancy: AirArray,
) -> None:
    """Add the buoyancy between two cells to the face that they share; no air goes through the ground or the lid."""
    num_cells_x, num_cells_y, num_cells_z = buoyancy.shape
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            z_rates[index_x, index_y, 0] = 0.0
            z_rates[index_x, index_y, num_cells_z] = 0.0
            for index_z in range(1, num_cells_z):
                z_rates[index_x, index_y, index_z] += 0.5 * (
                    buoyancy[index_x, index_y, index_z] + buoyancy[index_x, index_y, index_z - 1]
                )


def _compute_velocity_rates(
    *,
    velocity: Velocity,
    buoyancy: AirArray,
    cell_widths: Vector,
) -> Velocity:
    """
    Compute how the flow carries its own momentum, and how buoyancy lifts it.

    Each component has cells of its own, centred on its faces. The flow through the sides of those cells is the average of the flow through the two real cells that they straddle.
    """
    x_rates = carry_fields.compute_carrying_rates(
        values=velocity.x_faces,
        face_velocities_x=combine_grids.average_with_left_x(velocity.x_faces),
        face_velocities_y=combine_grids.average_with_left_x(velocity.y_faces),
        face_velocities_z=combine_grids.average_with_left_x(velocity.z_faces),
        cell_widths=cell_widths,
    )
    y_rates = carry_fields.compute_carrying_rates(
        values=velocity.y_faces,
        face_velocities_x=combine_grids.average_with_left_y(velocity.x_faces),
        face_velocities_y=combine_grids.average_with_left_y(velocity.y_faces),
        face_velocities_z=combine_grids.average_with_left_y(velocity.z_faces),
        cell_widths=cell_widths,
    )
    z_rates = carry_fields.compute_carrying_rates(
        values=velocity.z_faces,
        face_velocities_x=combine_grids.average_neighbouring_layers(velocity.x_faces, has_still_edges=False),
        face_velocities_y=combine_grids.average_neighbouring_layers(velocity.y_faces, has_still_edges=False),
        face_velocities_z=combine_grids.average_neighbouring_layers(velocity.z_faces, has_still_edges=True),
        cell_widths=cell_widths,
    )
    _add_lift(z_rates, buoyancy=buoyancy)
    return Velocity(
        x_faces=x_rates,
        y_faces=y_rates,
        z_faces=z_rates,
    )


##
## === TIME STEPS
##


def _take_euler_step(
    *,
    state: AirState,
    atmosphere: Atmosphere,
    time_step: float,
) -> AirState:
    """Move the air on by one step, as if its rates of change stayed the same throughout."""
    cell_widths = atmosphere.domain.cell_widths
    velocity = state.velocity
    velocity_rates = _compute_velocity_rates(
        velocity=velocity,
        buoyancy=condense_water.compute_buoyancy(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        ),
        cell_widths=cell_widths,
    )
    scalar_rates = [
        carry_fields.compute_carrying_rates(
            values=_values,
            face_velocities_x=velocity.x_faces,
            face_velocities_y=velocity.y_faces,
            face_velocities_z=velocity.z_faces,
            cell_widths=cell_widths,
        ) for _values in (state.liquid_theta, state.total_water)
    ]
    return AirState(
        velocity=remove_divergence.remove_divergence(
            Velocity(
                x_faces=combine_grids.apply_rates(
                    velocity.x_faces,
                    rates=velocity_rates.x_faces,
                    time_step=time_step,
                ),
                y_faces=combine_grids.apply_rates(
                    velocity.y_faces,
                    rates=velocity_rates.y_faces,
                    time_step=time_step,
                ),
                z_faces=combine_grids.apply_rates(
                    velocity.z_faces,
                    rates=velocity_rates.z_faces,
                    time_step=time_step,
                ),
            ),
            cell_widths=cell_widths,
        ),
        liquid_theta=combine_grids.apply_rates(
            state.liquid_theta,
            rates=scalar_rates[0],
            time_step=time_step,
        ),
        total_water=combine_grids.apply_rates(
            state.total_water,
            rates=scalar_rates[1],
            time_step=time_step,
        ),
        time=state.time + time_step,
    )


def compute_time_step(
    state: AirState,
    *,
    cell_widths: Vector,
) -> float:
    """Choose a step that moves air by only part of a cell, along every axis."""
    time_step = MAX_TIME_STEP
    for max_speed, cell_width in zip(state.velocity.max_speeds, cell_widths, strict=True):
        if max_speed * time_step > COURANT_NUMBER * cell_width:
            time_step = COURANT_NUMBER * cell_width / max_speed
    return time_step


def advance_air(
    state: AirState,
    *,
    atmosphere: Atmosphere,
    time_step: float,
) -> AirState:
    """Average the start with the result of two steps, which is accurate to second order (Heun's method)."""
    first_state = _take_euler_step(
        state=state,
        atmosphere=atmosphere,
        time_step=time_step,
    )
    second_state = _take_euler_step(
        state=first_state,
        atmosphere=atmosphere,
        time_step=time_step,
    )
    ## the average of two flows without divergence has none either
    return AirState(
        velocity=Velocity(
            x_faces=combine_grids.average_grids(state.velocity.x_faces, second_state.velocity.x_faces),
            y_faces=combine_grids.average_grids(state.velocity.y_faces, second_state.velocity.y_faces),
            z_faces=combine_grids.average_grids(state.velocity.z_faces, second_state.velocity.z_faces),
        ),
        liquid_theta=combine_grids.average_grids(state.liquid_theta, second_state.liquid_theta),
        total_water=combine_grids.average_grids(state.total_water, second_state.total_water),
        time=state.time + time_step,
    )


def advance_until(
    state: AirState,
    *,
    atmosphere: Atmosphere,
    end_time: float,
    drive: Drive | None = None,
) -> AirState:
    """Take as many steps as it takes to land on `end_time`; without a `drive`, nothing feeds the air."""
    while state.time < end_time:
        time_step = compute_time_step(state, cell_widths=atmosphere.domain.cell_widths)
        remaining_time = end_time - state.time
        is_last_step = remaining_time <= time_step * (1.0 + 1e-9)
        if is_last_step:
            time_step = remaining_time
        state = advance_air(
            state,
            atmosphere=atmosphere,
            time_step=time_step,
        )
        if drive is not None:
            state = drive_air.apply_drive(
                state,
                drive=drive,
                atmosphere=atmosphere,
                time_step=time_step,
            )
        if is_last_step:
            ## land exactly, whatever rounding did
            return dataclasses.replace(state, time=end_time)
    return state


## } MODULE
