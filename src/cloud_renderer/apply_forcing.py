## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from heimdall import validate_arrays, validate_types
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import condense_water, generate_atmospheres
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.grid_types import AirArray

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Forcing:
    """
    What acts on the air from outside: heat and moisture from the ground, and a slow relaxation back to the weather it started with.

    Without the relaxation, the air would grow warmer and moister for as long as the ground feeds it. In nature, sinking air, heat lost to space, and fresh air from elsewhere prevent that. The relaxation stands in for all of them. It acts on the average of each layer, so it leaves the difference between a cloud and its surroundings alone.

    Fields
    ---
    - `ground_heating_w_per_m2`, `ground_evaporation_w_per_m2`:
        The power that goes into warming the lowest air, and into evaporating water into it, in W/m^2. Either the same everywhere, or one value for each column of cells, with shape (num_cells_x, num_cells_y); see `heat_ground`.

    - `relaxation_time_s`:
        How long the relaxation takes to undo most of a change (all but 1/e of it), in s.

    - `average_wind_m_per_s`:
        The average wind along x that the relaxation aims for in each layer of cells, in m/s.
    """

    ground_heating_w_per_m2: FloatArray | float
    ground_evaporation_w_per_m2: FloatArray | float
    relaxation_time_s: float
    average_wind_m_per_s: FloatArray

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.relaxation_time_s,
            param_name="relaxation_time_s",
            require_positive=True,
            allow_zero=False,
        )
        for param_name in (
                "ground_heating_w_per_m2",
                "ground_evaporation_w_per_m2",
                "average_wind_m_per_s",
        ):
            validate_arrays.ensure_finite_array(
                array=numpy.asarray(
                    getattr(
                        self,
                        param_name,
                    ),
                ),
                param_name=param_name,
            )


##
## === APPLYING THE FORCING
##


def _relax_layer_averages(
    *,
    values: AirArray,
    target_averages: FloatArray | float,
    fraction: float,
) -> AirArray:
    """Shift each layer as a whole, so that its average moves by `fraction` of the way to the target."""
    ## add up with 64-bit numbers, because rounding errors pile up in the sum over a whole layer
    layer_averages = numpy.mean(
        values,
        axis=(0, 1),
        dtype=numpy.float64,
    )
    shifts = numpy.asarray(
        fraction * (target_averages - layer_averages),
        dtype=values.dtype,
    )
    return values + shifts


def apply_forcing(
    flow_fields: FlowFields,
    *,
    forcing: Forcing,
    atmosphere: Atmosphere,
    time_step_s: float,
) -> FlowFields:
    """Heat, moisten, and relax the air for one step; `atmosphere` is the weather that it relaxes towards."""
    fraction = -float(numpy.expm1(-time_step_s / forcing.relaxation_time_s))
    liquid_potential_temperature_k = _relax_layer_averages(
        values=flow_fields.liquid_potential_temperature_k,
        target_averages=atmosphere.potential_temperature_k,
        fraction=fraction,
    )
    total_water_kg_per_kg = _relax_layer_averages(
        values=flow_fields.total_water_kg_per_kg,
        target_averages=atmosphere.total_water_kg_per_kg,
        fraction=fraction,
    )
    ## the lowest cells hold this much air above each square metre of ground, in kg/m^2
    layer_mass = atmosphere.densities_kg_per_m3[0] * atmosphere.domain.cell_widths_m[2]
    heat_per_potential_temperature = (
        generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K * atmosphere.temperature_ratio[0]
    )
    liquid_potential_temperature_k[:, :, 0] += time_step_s * forcing.ground_heating_w_per_m2 / (
        layer_mass * heat_per_potential_temperature
    )
    total_water_kg_per_kg[:, :, 0] += time_step_s * forcing.ground_evaporation_w_per_m2 / (
        layer_mass * condense_water.EVAPORATION_HEAT_J_PER_KG
    )
    ## shifting a layer sideways as a whole piles up no air, so the flow stays free of divergence
    return FlowFields(
        velocity_m_per_s=Velocity(
            x_faces=_relax_layer_averages(
                values=flow_fields.velocity_m_per_s.x_faces,
                target_averages=forcing.average_wind_m_per_s,
                fraction=fraction,
            ),
            y_faces=_relax_layer_averages(
                values=flow_fields.velocity_m_per_s.y_faces,
                target_averages=0.0,
                fraction=fraction,
            ),
            z_faces=flow_fields.velocity_m_per_s.z_faces,
        ),
        liquid_potential_temperature_k=liquid_potential_temperature_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        sim_time_s=flow_fields.sim_time_s,
    )


## } MODULE
