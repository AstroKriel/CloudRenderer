## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## third-party
import numba
import numpy

## personal
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import (
    advect_fields,
    apply_forcing,
    combine_grids,
    condense_water,
    drop_ice,
    drop_rain,
    generate_atmospheres,
    remove_divergence,
    shift_layers,
)
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.generate_atmospheres import Atmosphere, DensityProfile
from cloud_renderer.grid_types import AirArray

##
## === GLOBAL PARAMS
##

## the fraction of a cell that air may cross in one step
COURANT_NUMBER: float = 0.4
## even slow air bobs up and down, about once in seven minutes; steps of 15 s or more add energy to that
MAX_TIME_STEP_S: float = 10.0

##
## === RATES OF CHANGE
##


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _add_buoyancy(
    z_rates: AirArray,
    buoyancy: AirArray,
) -> None:
    """Add the buoyancy between two cells to the face that they share; no air goes through the ground or the top."""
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
    velocity_m_per_s: Velocity,
    advecting_velocity_m_per_s: Velocity,
    buoyancy: AirArray,
    cell_widths_m: Vector,
    density_profile: DensityProfile,
) -> Velocity:
    """
    Compute how the flow advects its own momentum, and how buoyancy lifts it. The part of the flow that advects may leave out the wind of each layer.

    Each component has cells of its own, centred on its faces. The flow through the sides of those cells is the average of the flow through the two real cells that they straddle.
    """
    x_rates = advect_fields.compute_advection_rates(
        values=velocity_m_per_s.x_faces,
        face_velocities_x=combine_grids.average_with_left_x(advecting_velocity_m_per_s.x_faces),
        face_velocities_y=combine_grids.average_with_left_x(advecting_velocity_m_per_s.y_faces),
        face_velocities_z=combine_grids.average_with_left_x(advecting_velocity_m_per_s.z_faces),
        cell_widths_m=cell_widths_m,
        density_profile=density_profile,
    )
    y_rates = advect_fields.compute_advection_rates(
        values=velocity_m_per_s.y_faces,
        face_velocities_x=combine_grids.average_with_left_y(advecting_velocity_m_per_s.x_faces),
        face_velocities_y=combine_grids.average_with_left_y(advecting_velocity_m_per_s.y_faces),
        face_velocities_z=combine_grids.average_with_left_y(advecting_velocity_m_per_s.z_faces),
        cell_widths_m=cell_widths_m,
        density_profile=density_profile,
    )
    ## up here, advect the air itself rather than its speed from the layers to the faces between them, so that as much
    ## air enters these cells as leaves them
    cell_densities, face_densities = density_profile
    face_centered_density_profile = generate_atmospheres.compute_density_profile(face_densities)
    z_rates = advect_fields.compute_advection_rates(
        values=velocity_m_per_s.z_faces,
        face_velocities_x=combine_grids.average_neighbouring_layers(
            cell_densities * advecting_velocity_m_per_s.x_faces,
            has_still_edges=False,
        ) / face_densities,
        face_velocities_y=combine_grids.average_neighbouring_layers(
            cell_densities * advecting_velocity_m_per_s.y_faces,
            has_still_edges=False,
        ) / face_densities,
        face_velocities_z=combine_grids.average_neighbouring_layers(
            face_densities * advecting_velocity_m_per_s.z_faces,
            has_still_edges=True,
        ) / face_centered_density_profile.faces_kg_per_m3,
        cell_widths_m=cell_widths_m,
        density_profile=face_centered_density_profile,
    )
    _add_buoyancy(z_rates, buoyancy=buoyancy)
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
    flow_fields: FlowFields,
    atmosphere: Atmosphere,
    density_profile: DensityProfile,
    layer_winds_m_per_s: AirArray,
    time_step_s: float,
) -> FlowFields:
    """
    Move the air on by one step, as if its rates of change stayed the same throughout.

    This leaves out what the wind of each layer advects, and the pressure that removes the divergence.
    """
    cell_widths_m = atmosphere.domain.cell_widths_m
    velocity_m_per_s = flow_fields.velocity_m_per_s
    advecting_velocity_m_per_s = shift_layers.subtract_layer_winds(
        velocity_m_per_s,
        layer_winds_m_per_s=layer_winds_m_per_s,
    )
    cloud_water_kg_per_kg = condense_water.compute_cloud_water(
        liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
        total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
        atmosphere=atmosphere,
    )
    velocity_rates = _compute_velocity_rates(
        velocity_m_per_s=velocity_m_per_s,
        advecting_velocity_m_per_s=advecting_velocity_m_per_s,
        buoyancy=condense_water.compute_buoyancy(
            liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
            total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
            cloud_water_kg_per_kg=cloud_water_kg_per_kg,
            atmosphere=atmosphere,
        ),
        cell_widths_m=cell_widths_m,
        density_profile=density_profile,
    )
    scalar_rates = [
        advect_fields.compute_advection_rates(
            values=_values,
            face_velocities_x=advecting_velocity_m_per_s.x_faces,
            face_velocities_y=advecting_velocity_m_per_s.y_faces,
            face_velocities_z=advecting_velocity_m_per_s.z_faces,
            cell_widths_m=cell_widths_m,
            density_profile=density_profile,
        ) for _values in (flow_fields.liquid_potential_temperature_k, flow_fields.total_water_kg_per_kg)
    ]
    ice_falling_rates = drop_ice.compute_ice_falling_rates(
        liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
        cloud_water_kg_per_kg=cloud_water_kg_per_kg,
        atmosphere=atmosphere,
        density_profile=density_profile,
    )
    raining_rates = drop_rain.compute_raining_rates(
        liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
        total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
        cloud_water_kg_per_kg=cloud_water_kg_per_kg,
        atmosphere=atmosphere,
        density_profile=density_profile,
    )
    return FlowFields(
        velocity_m_per_s=Velocity(
            x_faces=combine_grids.apply_rates(
                velocity_m_per_s.x_faces,
                rates=velocity_rates.x_faces,
                time_step_s=time_step_s,
            ),
            y_faces=combine_grids.apply_rates(
                velocity_m_per_s.y_faces,
                rates=velocity_rates.y_faces,
                time_step_s=time_step_s,
            ),
            z_faces=combine_grids.apply_rates(
                velocity_m_per_s.z_faces,
                rates=velocity_rates.z_faces,
                time_step_s=time_step_s,
            ),
        ),
        liquid_potential_temperature_k=combine_grids.apply_rates(
            flow_fields.liquid_potential_temperature_k,
            rates=scalar_rates[0] + ice_falling_rates[0] + raining_rates[0],
            time_step_s=time_step_s,
        ),
        total_water_kg_per_kg=combine_grids.apply_rates(
            flow_fields.total_water_kg_per_kg,
            rates=scalar_rates[1] + ice_falling_rates[1] + raining_rates[1],
            time_step_s=time_step_s,
        ),
        sim_time_s=flow_fields.sim_time_s + time_step_s,
    )


def _remove_divergence(
    *,
    flow_fields: FlowFields,
    cell_widths_m: Vector,
    density_profile: DensityProfile,
) -> FlowFields:
    return dataclasses.replace(
        flow_fields,
        velocity_m_per_s=remove_divergence.remove_divergence(
            flow_fields.velocity_m_per_s,
            cell_widths_m=cell_widths_m,
            density_profile=density_profile,
        ),
    )


def compute_time_step(
    flow_fields: FlowFields,
    *,
    cell_widths_m: Vector,
) -> float:
    """
    Choose a step that moves air by only part of a cell, along every axis.

    The wind of each layer does not count, because the whole layer moves by the right distance however far that is. Two neighbouring layers may still only move apart by part of a cell.
    """
    layer_winds_m_per_s = shift_layers.compute_layer_winds(flow_fields.velocity_m_per_s)
    max_speed_x, max_speed_y, max_speed_z = shift_layers.subtract_layer_winds(
        flow_fields.velocity_m_per_s,
        layer_winds_m_per_s=layer_winds_m_per_s,
    ).max_speeds
    max_speed_apart = float(
        numpy.max(
            numpy.abs(numpy.diff(layer_winds_m_per_s)),
            initial=0.0,
        ),
    )
    time_step_s = MAX_TIME_STEP_S
    for max_speed, cell_width_m in zip(
        (max(max_speed_x, max_speed_apart), max_speed_y, max_speed_z),
            cell_widths_m,
            strict=True,
    ):
        step_is_too_long = max_speed * time_step_s > COURANT_NUMBER * cell_width_m
        if step_is_too_long:
            time_step_s = COURANT_NUMBER * cell_width_m / max_speed
    return time_step_s


def advance_air(
    flow_fields: FlowFields,
    *,
    atmosphere: Atmosphere,
    time_step_s: float,
) -> FlowFields:
    """
    Average the start with the result of two steps, which is accurate to second order (Heun's method).

    Meanwhile, the average wind of each layer moves the whole layer, as FARGO does for the rings of a disc around a star; see Masset (2000), A&AS 141, 165. The two steps only follow how the flow differs from that wind, which is much slower high up. The start and the first step are moved to where the layers are at the end, so that everything is added up in the same place.
    """
    cell_widths_m = atmosphere.domain.cell_widths_m
    density_profile = generate_atmospheres.compute_density_profile(
        atmosphere.densities_kg_per_m3.astype(flow_fields.liquid_potential_temperature_k.dtype),
    )
    layer_winds_m_per_s = shift_layers.compute_layer_winds(flow_fields.velocity_m_per_s)
    shifted_initial_flow_fields, shifted_first_step_flow_fields = (
        shift_layers.shift_air(
            _flow_fields,
            layer_winds_m_per_s=layer_winds_m_per_s,
            time_step_s=time_step_s,
            cell_width_x_m=cell_widths_m[0],
            density_profile=density_profile,
        ) for _flow_fields in (
            flow_fields,
            _take_euler_step(
                flow_fields=flow_fields,
                atmosphere=atmosphere,
                density_profile=density_profile,
                layer_winds_m_per_s=layer_winds_m_per_s,
                time_step_s=time_step_s,
            ),
        )
    )
    second_step_flow_fields = _take_euler_step(
        flow_fields=_remove_divergence(
            flow_fields=shifted_first_step_flow_fields,
            cell_widths_m=cell_widths_m,
            density_profile=density_profile,
        ),
        atmosphere=atmosphere,
        density_profile=density_profile,
        layer_winds_m_per_s=layer_winds_m_per_s,
        time_step_s=time_step_s,
    )
    return _remove_divergence(
        flow_fields=FlowFields(
            velocity_m_per_s=Velocity(
                x_faces=combine_grids.average_grids(
                    shifted_initial_flow_fields.velocity_m_per_s.x_faces,
                    second_step_flow_fields.velocity_m_per_s.x_faces,
                ),
                y_faces=combine_grids.average_grids(
                    shifted_initial_flow_fields.velocity_m_per_s.y_faces,
                    second_step_flow_fields.velocity_m_per_s.y_faces,
                ),
                z_faces=combine_grids.average_grids(
                    shifted_initial_flow_fields.velocity_m_per_s.z_faces,
                    second_step_flow_fields.velocity_m_per_s.z_faces,
                ),
            ),
            liquid_potential_temperature_k=combine_grids.average_grids(
                shifted_initial_flow_fields.liquid_potential_temperature_k,
                second_step_flow_fields.liquid_potential_temperature_k,
            ),
            total_water_kg_per_kg=combine_grids.average_grids(
                shifted_initial_flow_fields.total_water_kg_per_kg,
                second_step_flow_fields.total_water_kg_per_kg,
            ),
            sim_time_s=flow_fields.sim_time_s + time_step_s,
        ),
        cell_widths_m=cell_widths_m,
        density_profile=density_profile,
    )


def advance_until(
    flow_fields: FlowFields,
    *,
    atmosphere: Atmosphere,
    end_time_s: float,
    forcing: Forcing | None = None,
) -> FlowFields:
    """Take as many steps as it takes to land on `end_time_s`; without a `forcing`, nothing feeds the air."""
    while flow_fields.sim_time_s < end_time_s:
        time_step_s = compute_time_step(flow_fields, cell_widths_m=atmosphere.domain.cell_widths_m)
        remaining_time_s = end_time_s - flow_fields.sim_time_s
        is_last_step = remaining_time_s <= time_step_s * (1.0 + 1e-9)
        if is_last_step:
            time_step_s = remaining_time_s
        flow_fields = advance_air(
            flow_fields,
            atmosphere=atmosphere,
            time_step_s=time_step_s,
        )
        if forcing is not None:
            flow_fields = apply_forcing.apply_forcing(
                flow_fields,
                forcing=forcing,
                atmosphere=atmosphere,
                time_step_s=time_step_s,
            )
        if is_last_step:
            ## land exactly, whatever rounding did
            return dataclasses.replace(flow_fields, sim_time_s=end_time_s)
    return flow_fields


## } MODULE
