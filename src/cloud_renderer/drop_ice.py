## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

## local
from cloud_renderer import condense_water
from cloud_renderer.generate_atmospheres import Atmosphere, DensityProfile
from cloud_renderer.grid_types import AirArray

##
## === GLOBAL PARAMS
##

## how fast crystals fall, in m/s, is this times a power of the ice per volume in kg/m^3, from Heymsfield &
## Donner (1990), J. Atmos. Sci. 47, 1865; where there is more ice, the crystals are larger
FALL_COEFFICIENT: float = 3.29
FALL_EXPONENT: float = 0.16

##
## === FALLING
##


@numba.njit(error_model="numpy")
def compute_fall_speed(
    ice_density_kg_per_m3: float,
) -> float:
    """Compute how fast ice falls through the air, in m/s; `ice_density_kg_per_m3` is the ice per volume of air."""
    return FALL_COEFFICIENT * ice_density_kg_per_m3**FALL_EXPONENT


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_column_ice_falling_rates(
    liquid_potential_temperature_k: AirArray,
    cloud_water_kg_per_kg: AirArray,
    temperature_ratio: AirArray,
    density_profile: DensityProfile,
    cell_width_z_m: float,
) -> tuple[AirArray, AirArray]:
    num_cells_x, num_cells_y, num_cells_z = cloud_water_kg_per_kg.shape
    potential_temperature_rates = numpy.empty_like(liquid_potential_temperature_k)
    water_rates = numpy.empty_like(cloud_water_kg_per_kg)
    heating_per_ice_k = condense_water.HEATING_PER_WATER_K + condense_water.HEATING_PER_FROZEN_WATER_K
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            flux_above = 0.0
            for index_z in range(num_cells_z - 1, -1, -1):
                cloud_water = cloud_water_kg_per_kg[index_x, index_y, index_z]
                flux_below = 0.0
                ## nothing falls through the ground; it is too warm for ice there anyway
                if cloud_water > 0.0 and index_z > 0:
                    temperature_k = condense_water.compute_temperature(
                        liquid_potential_temperature_k[index_x, index_y, index_z] *
                        temperature_ratio[index_z],
                        cloud_water,
                    )
                    ice_density = density_profile.cells_kg_per_m3[
                        index_z] * cloud_water * condense_water.compute_ice_fraction(temperature_k)
                    flux_below = ice_density * compute_fall_speed(ice_density)
                water_rate = (flux_above -
                              flux_below) / (density_profile.cells_kg_per_m3[index_z] * cell_width_z_m)
                water_rates[index_x, index_y, index_z] = water_rate
                ## ice arrives without warming the air, so if it all evaporated, the air would be colder than before
                potential_temperature_rates[
                    index_x,
                    index_y,
                    index_z,
                ] = (-heating_per_ice_k * water_rate / temperature_ratio[index_z])
                flux_above = flux_below
    return potential_temperature_rates, water_rates


def compute_ice_falling_rates(
    *,
    liquid_potential_temperature_k: AirArray,
    cloud_water_kg_per_kg: AirArray,
    atmosphere: Atmosphere,
    density_profile: DensityProfile,
) -> tuple[AirArray, AirArray]:
    """
    Compute how fast falling ice changes `liquid_potential_temperature_k` and the total water of each cell.

    Droplets are so small that they float along with the air. Ice crystals are larger, and leave streaks below a cloud, until they reach air that is dry enough to evaporate them.
    """
    return _compute_column_ice_falling_rates(
        liquid_potential_temperature_k,
        cloud_water_kg_per_kg,
        atmosphere.temperature_ratio.astype(liquid_potential_temperature_k.dtype),
        density_profile,
        atmosphere.domain.cell_widths_m[2],
    )


## } MODULE
