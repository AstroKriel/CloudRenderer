## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

## local
from cloud_renderer import make_atmospheres
from cloud_renderer.grid_types import AirArray
from cloud_renderer.make_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

LATENT_HEAT_J_PER_KG: float = 2.5e6  # released when water vapour condenses, in J/kg
MASS_RATIO: float = 0.622  # of a water molecule to an average one in dry air
HEATING_PER_WATER_K: float = LATENT_HEAT_J_PER_KG / make_atmospheres.HEAT_CAPACITY_J_PER_KG_K
MAX_NEWTON_STEPS: int = 20
MAX_TEMPERATURE_ERROR_K: float = 1e-6

##
## === SATURATION
##


@numba.njit(error_model="numpy")
def compute_saturation_water(
    temperature_k: float,
    pressure_pa: float,
) -> float:
    """
    Compute the most vapour that air can hold, in kg per kg of air (vapour pressure from Bolton, 1980).

    It doubles for every 10 K or so, which is why rising, cooling air makes cloud.
    """
    vapour_pressure = 611.2 * numpy.exp(17.67 * (temperature_k - 273.15) / (temperature_k - 29.65))
    return MASS_RATIO * vapour_pressure / (pressure_pa - (1.0 - MASS_RATIO) * vapour_pressure)


@numba.njit(error_model="numpy")
def compute_liquid_water(
    liquid_temperature_k: float,
    total_water_kg_per_kg: float,
    pressure_pa: float,
) -> float:
    """
    Compute how much of the water is liquid, given the temperature that the air would have with none.

    Condensing warms the air, and warmer air holds more vapour. Newton's method finds the temperature where the two agree.
    """
    if total_water_kg_per_kg <= compute_saturation_water(liquid_temperature_k, pressure_pa):
        return 0.0
    temperature_k = liquid_temperature_k
    for _ in range(MAX_NEWTON_STEPS):
        saturation_water_kg_per_kg = compute_saturation_water(temperature_k, pressure_pa)
        saturation_slope = saturation_water_kg_per_kg * 17.67 * 243.5 / (temperature_k - 29.65)**2
        excess = liquid_temperature_k + HEATING_PER_WATER_K * (
            total_water_kg_per_kg - saturation_water_kg_per_kg
        ) - temperature_k
        temperature_step = excess / (1.0 + HEATING_PER_WATER_K * saturation_slope)
        temperature_k += temperature_step
        if abs(temperature_step) < MAX_TEMPERATURE_ERROR_K:
            break
    return max((temperature_k - liquid_temperature_k) / HEATING_PER_WATER_K, 0.0)


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _condense_cells(
    liquid_theta_k: AirArray,
    total_water_kg_per_kg: AirArray,
    exner: AirArray,
    pressure_pa: AirArray,
) -> AirArray:
    num_cells_x, num_cells_y, num_cells_z = liquid_theta_k.shape
    liquid_water_kg_per_kg = numpy.empty_like(liquid_theta_k)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                liquid_water_kg_per_kg[index_x, index_y, index_z] = compute_liquid_water(
                    liquid_theta_k[index_x, index_y, index_z] * exner[index_z],
                    total_water_kg_per_kg[index_x, index_y, index_z],
                    pressure_pa[index_z],
                )
    return liquid_water_kg_per_kg


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _lift_cells(
    liquid_theta_k: AirArray,
    total_water_kg_per_kg: AirArray,
    cloud_water_kg_per_kg: AirArray,
    exner: AirArray,
    virtual_theta_k: AirArray,
) -> AirArray:
    num_cells_x, num_cells_y, num_cells_z = liquid_theta_k.shape
    buoyancy = numpy.empty_like(liquid_theta_k)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                liquid = cloud_water_kg_per_kg[index_x, index_y, index_z]
                vapour = total_water_kg_per_kg[index_x, index_y, index_z] - liquid
                theta_k = liquid_theta_k[index_x, index_y,
                                         index_z] + HEATING_PER_WATER_K * liquid / exner[index_z]
                virtual_factor = 1.0 + make_atmospheres.VAPOUR_LIGHTNESS * vapour - liquid
                buoyancy[index_x, index_y, index_z] = make_atmospheres.GRAVITY_M_PER_S2 * (
                    theta_k * virtual_factor / virtual_theta_k[index_z] - 1.0
                )
    return buoyancy


##
## === CLOUD WATER AND LIFT
##


def compute_cloud_water(
    *,
    liquid_theta_k: AirArray,
    total_water_kg_per_kg: AirArray,
    atmosphere: Atmosphere,
) -> AirArray:
    """Compute the liquid water in each cell, in kg per kg of air."""
    return _condense_cells(
        liquid_theta_k=liquid_theta_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        exner=atmosphere.exner.astype(liquid_theta_k.dtype),
        pressure_pa=atmosphere.pressure_pa.astype(liquid_theta_k.dtype),
    )


def compute_buoyancy(
    *,
    liquid_theta_k: AirArray,
    total_water_kg_per_kg: AirArray,
    atmosphere: Atmosphere,
) -> AirArray:
    """
    Compute the upward push on each cell, in m/s^2.

    Three things count: warm air is light, vapour is lighter than air, and droplets are dead weight.
    """
    cloud_water_kg_per_kg = compute_cloud_water(
        liquid_theta_k=liquid_theta_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        atmosphere=atmosphere,
    )
    return _lift_cells(
        liquid_theta_k=liquid_theta_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        cloud_water_kg_per_kg=cloud_water_kg_per_kg,
        exner=atmosphere.exner.astype(liquid_theta_k.dtype),
        virtual_theta_k=atmosphere.virtual_theta_k.astype(liquid_theta_k.dtype),
    )


## } MODULE
