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

## all from Klemp & Wilhelmson (1978), J. Atmos. Sci. 35, 1070, who follow Kessler (1969)
## cloud above this much, in kg per kg of air, turns into rain by itself, at this rate, in 1/s
MIN_RAINING_WATER_KG_PER_KG: float = 1.0e-3
RAINING_RATE_PER_S: float = 1.0e-3
## falling drops sweep up the cloud in their way (accretion) at this rate, in 1/s, times a power of the rain per kg of air
ACCRETION_RATE_PER_S: float = 2.2
ACCRETION_EXPONENT: float = 0.875
## how fast drops fall, in m/s, is this times a power of the rain per volume, in g/cm^3; heavier rain has larger drops
FALL_COEFFICIENT: float = 36.34
FALL_EXPONENT: float = 0.1364
G_PER_CM3_PER_KG_PER_M3: float = 1.0e-3

##
## === RAINING
##


@numba.njit(error_model="numpy")
def compute_rain_density(
    rain_flux_kg_per_m2_s: float,
    air_density_kg_per_m3: float,
    ground_density_kg_per_m3: float,
) -> float:
    """Compute how much rain is in the air, in kg/m^3, from how much falls through it; drops fall faster in thin air."""
    fall_factor = FALL_COEFFICIENT * G_PER_CM3_PER_KG_PER_M3**FALL_EXPONENT * numpy.sqrt(
        ground_density_kg_per_m3 / air_density_kg_per_m3,
    )
    return (rain_flux_kg_per_m2_s / fall_factor)**(1.0 / (1.0 + FALL_EXPONENT))


@numba.njit(error_model="numpy")
def compute_evaporation_rate(
    rain_density_kg_per_m3: float,
    air_density_kg_per_m3: float,
    pressure_pa: float,
    vapour_kg_per_kg: float,
    saturation_water_kg_per_kg: float,
) -> float:
    """Compute how quickly rain evaporates into air that is not saturated, in kg per kg of air per second."""
    rain_density = G_PER_CM3_PER_KG_PER_M3 * rain_density_kg_per_m3
    air_density = G_PER_CM3_PER_KG_PER_M3 * air_density_kg_per_m3
    pressure_hpa = 0.01 * pressure_pa
    ventilation = 1.6 + 124.9 * rain_density**0.2046
    return (1.0 - vapour_kg_per_kg / saturation_water_kg_per_kg) * ventilation * rain_density**0.525 / (
        (5.4e5 + 2.55e6 / (pressure_hpa * saturation_water_kg_per_kg)) * air_density
    )


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_column_raining_rates(
    liquid_potential_temperature_k: AirArray,
    total_water_kg_per_kg: AirArray,
    cloud_water_kg_per_kg: AirArray,
    temperature_ratio: AirArray,
    pressure_pa: AirArray,
    density_profile: DensityProfile,
    cell_width_z_m: float,
) -> tuple[AirArray, AirArray]:
    num_cells_x, num_cells_y, num_cells_z = cloud_water_kg_per_kg.shape
    potential_temperature_rates = numpy.zeros_like(liquid_potential_temperature_k)
    water_rates = numpy.zeros_like(cloud_water_kg_per_kg)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            rain_flux = 0.0
            for index_z in range(num_cells_z - 1, -1, -1):
                cloud_water = cloud_water_kg_per_kg[index_x, index_y, index_z]
                if cloud_water <= 0.0 and rain_flux <= 0.0:
                    continue
                air_density = density_profile.cells_kg_per_m3[index_z]
                layer_mass = air_density * cell_width_z_m
                rain_density = compute_rain_density(
                    rain_flux,
                    air_density,
                    density_profile.cells_kg_per_m3[0],
                )
                temperature_k = condense_water.compute_temperature(
                    liquid_potential_temperature_k[index_x, index_y, index_z] * temperature_ratio[index_z],
                    cloud_water,
                )
                if cloud_water > 0.0:
                    raining_rate = RAINING_RATE_PER_S * max(
                        cloud_water - MIN_RAINING_WATER_KG_PER_KG,
                        0.0,
                    ) + ACCRETION_RATE_PER_S * cloud_water * (rain_density / air_density)**ACCRETION_EXPONENT
                else:
                    evaporation_rate = compute_evaporation_rate(
                        rain_density,
                        air_density,
                        pressure_pa[index_z],
                        total_water_kg_per_kg[index_x, index_y, index_z],
                        condense_water.compute_saturation_water(temperature_k, pressure_pa[index_z]),
                    )
                    ## no more can evaporate than falls in from above
                    raining_rate = -min(max(evaporation_rate, 0.0), rain_flux / layer_mass)
                rain_flux = max(rain_flux + raining_rate * layer_mass, 0.0)
                water_rates[index_x, index_y, index_z] = -raining_rate
                ## cloud that rains out leaves its heat behind, and rain that evaporates takes it from the air
                heating_per_water_k = condense_water.compute_heating_per_water(temperature_k)
                potential_temperature_rates[
                    index_x,
                    index_y,
                    index_z,
                ] = (heating_per_water_k * raining_rate / temperature_ratio[index_z])
    return potential_temperature_rates, water_rates


def compute_raining_rates(
    *,
    liquid_potential_temperature_k: AirArray,
    total_water_kg_per_kg: AirArray,
    cloud_water_kg_per_kg: AirArray,
    atmosphere: Atmosphere,
    density_profile: DensityProfile,
) -> tuple[AirArray, AirArray]:
    """
    Compute how fast rain changes `liquid_potential_temperature_k` and the total water of each cell.

    Rain starts where cloud is thick, sweeps up more cloud on its way down, and partly evaporates in the dry air below. It is taken to reach the ground at once, rather than after the few minutes that it needs, so it is not stored. Snow and hail are treated like rain, and melting is left out.
    """
    number_type = liquid_potential_temperature_k.dtype
    return _compute_column_raining_rates(
        liquid_potential_temperature_k,
        total_water_kg_per_kg,
        cloud_water_kg_per_kg,
        atmosphere.temperature_ratio.astype(number_type),
        atmosphere.pressure_pa.astype(number_type),
        density_profile,
        atmosphere.domain.cell_widths_m[2],
    )


## } MODULE
