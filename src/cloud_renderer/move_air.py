## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## third-party
import numpy
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import carry_fields, condense_water, drive_air, remove_divergence
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.drive_air import Drive
from cloud_renderer.make_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

## the fraction of a cell that air may cross in one step
COURANT_NUMBER: float = 0.4
## even slow air bobs up and down, about once in seven minutes; steps of 15 s or more add energy to that
MAX_TIME_STEP: float = 10.0

##
## === RATES OF CHANGE
##


def _average_with_left(
    values: FloatArray,
    *,
    axis: int,
) -> FloatArray:
    return 0.5 * (values + numpy.roll(values, 1, axis=axis))


def _compute_velocity_rates(
    velocity: Velocity,
    *,
    buoyancy: FloatArray,
    cell_width: float,
) -> Velocity:
    """
    Compute how the flow carries its own momentum, and how buoyancy lifts it.

    Each component has cells of its own, centred on its faces. The flow through the sides of those cells is the average of the flow through the two real cells that they straddle.
    """
    x_rates = carry_fields.compute_carrying_rates(
        values=velocity.x_faces,
        face_velocities_x=_average_with_left(velocity.x_faces, axis=0),
        face_velocities_y=_average_with_left(velocity.y_faces, axis=0),
        face_velocities_z=_average_with_left(velocity.z_faces, axis=0),
        cell_width=cell_width,
    )
    y_rates = carry_fields.compute_carrying_rates(
        values=velocity.y_faces,
        face_velocities_x=_average_with_left(velocity.x_faces, axis=1),
        face_velocities_y=_average_with_left(velocity.y_faces, axis=1),
        face_velocities_z=_average_with_left(velocity.z_faces, axis=1),
        cell_width=cell_width,
    )
    ## repeat the edge layers, so that there is one below the ground and one above the lid
    padding = ((0, 0), (0, 0), (1, 1))
    padded_x_faces = numpy.pad(velocity.x_faces, padding, mode="edge")
    padded_y_faces = numpy.pad(velocity.y_faces, padding, mode="edge")
    padded_z_faces = numpy.pad(velocity.z_faces, padding)
    z_rates = carry_fields.compute_carrying_rates(
        values=velocity.z_faces,
        face_velocities_x=0.5 * (padded_x_faces[:, :, 1:] + padded_x_faces[:, :, :-1]),
        face_velocities_y=0.5 * (padded_y_faces[:, :, 1:] + padded_y_faces[:, :, :-1]),
        face_velocities_z=0.5 * (padded_z_faces[:, :, 1:] + padded_z_faces[:, :, :-1]),
        cell_width=cell_width,
    )
    z_rates[:, :, 1:-1] += 0.5 * (buoyancy[:, :, 1:] + buoyancy[:, :, :-1])
    ## no air goes through the ground or the lid
    z_rates[:, :, 0] = 0.0
    z_rates[:, :, -1] = 0.0
    return Velocity(
        x_faces=x_rates,
        y_faces=y_rates,
        z_faces=z_rates,
    )


##
## === TIME STEPS
##


def _take_euler_step(
    state: AirState,
    *,
    atmosphere: Atmosphere,
    time_step: float,
) -> AirState:
    """Move the air on by one step, as if its rates of change stayed the same throughout."""
    cell_width = atmosphere.cell_width
    velocity = state.velocity
    velocity_rates = _compute_velocity_rates(
        velocity,
        buoyancy=condense_water.compute_buoyancy(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        ),
        cell_width=cell_width,
    )
    scalar_rates = [
        carry_fields.compute_carrying_rates(
            values=_values,
            face_velocities_x=velocity.x_faces,
            face_velocities_y=velocity.y_faces,
            face_velocities_z=velocity.z_faces,
            cell_width=cell_width,
        ) for _values in (state.liquid_theta, state.total_water)
    ]
    return AirState(
        velocity=remove_divergence.remove_divergence(
            Velocity(
                x_faces=velocity.x_faces + time_step * velocity_rates.x_faces,
                y_faces=velocity.y_faces + time_step * velocity_rates.y_faces,
                z_faces=velocity.z_faces + time_step * velocity_rates.z_faces,
            ),
            cell_width=cell_width,
        ),
        liquid_theta=state.liquid_theta + time_step * scalar_rates[0],
        total_water=state.total_water + time_step * scalar_rates[1],
        time=state.time + time_step,
    )


def compute_time_step(
    state: AirState,
    *,
    cell_width: float,
) -> float:
    """Choose a step that moves air by only part of a cell."""
    max_speed = state.velocity.max_speed
    if max_speed * MAX_TIME_STEP <= COURANT_NUMBER * cell_width:
        return MAX_TIME_STEP
    return COURANT_NUMBER * cell_width / max_speed


def advance_air(
    state: AirState,
    *,
    atmosphere: Atmosphere,
    time_step: float,
) -> AirState:
    """Average the start with the result of two steps, which is accurate to second order (Heun's method)."""
    first_state = _take_euler_step(
        state,
        atmosphere=atmosphere,
        time_step=time_step,
    )
    second_state = _take_euler_step(
        first_state,
        atmosphere=atmosphere,
        time_step=time_step,
    )
    ## the average of two flows without divergence has none either
    return AirState(
        velocity=Velocity(
            x_faces=0.5 * (state.velocity.x_faces + second_state.velocity.x_faces),
            y_faces=0.5 * (state.velocity.y_faces + second_state.velocity.y_faces),
            z_faces=0.5 * (state.velocity.z_faces + second_state.velocity.z_faces),
        ),
        liquid_theta=0.5 * (state.liquid_theta + second_state.liquid_theta),
        total_water=0.5 * (state.total_water + second_state.total_water),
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
        time_step = compute_time_step(state, cell_width=atmosphere.cell_width)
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
