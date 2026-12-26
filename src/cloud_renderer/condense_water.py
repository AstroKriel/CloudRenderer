## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy
from hlidskjalf.scene_types import FloatArray
from numpy.typing import NDArray

## local
from cloud_renderer import make_atmospheres
from cloud_renderer.make_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

LATENT_HEAT: float = 2.5e6  # released when water vapour condenses, in J/kg
MASS_RATIO: float = 0.622  # of a water molecule to an average one in dry air
HEATING_PER_WATER: float = LATENT_HEAT / make_atmospheres.HEAT_CAPACITY
MAX_NEWTON_STEPS: int = 20
MAX_TEMPERATURE_ERROR: float = 1e-6

##
## === SATURATION
##


@numba.njit(error_model="numpy")
def compute_saturation_water(
    temperature: float,
    pressure: float,
) -> float:
    """
    Compute the most vapour that air can hold, in kg per kg of air (vapour pressure from Bolton, 1980).

    It doubles for every 10 K or so, which is why rising, cooling air makes cloud.
    """
    vapour_pressure = 611.2 * numpy.exp(17.67 * (temperature - 273.15) / (temperature - 29.65))
    return MASS_RATIO * vapour_pressure / (pressure - (1.0 - MASS_RATIO) * vapour_pressure)


@numba.njit(error_model="numpy")
def compute_liquid_water(
    liquid_temperature: float,
    total_water: float,
    pressure: float,
) -> float:
    """
    Compute how much of the water is liquid, given the temperature that the air would have with none.

    Condensing warms the air, and warmer air holds more vapour. Newton's method finds the temperature where the two agree.
    """
    if total_water <= compute_saturation_water(liquid_temperature, pressure):
        return 0.0
    temperature = liquid_temperature
    for _ in range(MAX_NEWTON_STEPS):
        saturation_water = compute_saturation_water(temperature, pressure)
        saturation_slope = saturation_water * 17.67 * 243.5 / (temperature - 29.65)**2
        excess = liquid_temperature + HEATING_PER_WATER * (total_water - saturation_water) - temperature
        temperature_step = excess / (1.0 + HEATING_PER_WATER * saturation_slope)
        temperature += temperature_step
        if abs(temperature_step) < MAX_TEMPERATURE_ERROR:
            break
    return max((temperature - liquid_temperature) / HEATING_PER_WATER, 0.0)


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _condense_cells(
    liquid_theta: NDArray[numpy.float64],
    total_water: NDArray[numpy.float64],
    exner: NDArray[numpy.float64],
    pressure: NDArray[numpy.float64],
) -> NDArray[numpy.float64]:
    num_cells_x, num_cells_y, num_cells_z = liquid_theta.shape
    liquid_water = numpy.empty((num_cells_x, num_cells_y, num_cells_z))
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                liquid_water[index_x, index_y, index_z] = compute_liquid_water(
                    liquid_theta[index_x, index_y, index_z] * exner[index_z],
                    total_water[index_x, index_y, index_z],
                    pressure[index_z],
                )
    return liquid_water


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _lift_cells(
    liquid_theta: NDArray[numpy.float64],
    total_water: NDArray[numpy.float64],
    cloud_water: NDArray[numpy.float64],
    exner: NDArray[numpy.float64],
    virtual_theta: NDArray[numpy.float64],
) -> NDArray[numpy.float64]:
    num_cells_x, num_cells_y, num_cells_z = liquid_theta.shape
    buoyancy = numpy.empty((num_cells_x, num_cells_y, num_cells_z))
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                liquid = cloud_water[index_x, index_y, index_z]
                vapour = total_water[index_x, index_y, index_z] - liquid
                theta = liquid_theta[index_x, index_y, index_z] + HEATING_PER_WATER * liquid / exner[index_z]
                virtual_factor = 1.0 + make_atmospheres.VAPOUR_LIGHTNESS * vapour - liquid
                buoyancy[index_x, index_y, index_z] = make_atmospheres.GRAVITY * (
                    theta * virtual_factor / virtual_theta[index_z] - 1.0
                )
    return buoyancy


##
## === CLOUD WATER AND LIFT
##


def compute_cloud_water(
    *,
    liquid_theta: FloatArray,
    total_water: FloatArray,
    atmosphere: Atmosphere,
) -> FloatArray:
    """Compute the liquid water in each cell, in kg per kg of air."""
    return _condense_cells(
        liquid_theta=liquid_theta,
        total_water=total_water,
        exner=atmosphere.exner,
        pressure=atmosphere.pressure,
    )


def compute_buoyancy(
    *,
    liquid_theta: FloatArray,
    total_water: FloatArray,
    atmosphere: Atmosphere,
) -> FloatArray:
    """
    Compute the upward push on each cell, in m/s^2.

    Three things count: warm air is light, vapour is lighter than air, and droplets are dead weight.
    """
    cloud_water = compute_cloud_water(
        liquid_theta=liquid_theta,
        total_water=total_water,
        atmosphere=atmosphere,
    )
    return _lift_cells(
        liquid_theta=liquid_theta,
        total_water=total_water,
        cloud_water=cloud_water,
        exner=atmosphere.exner,
        virtual_theta=atmosphere.virtual_theta,
    )


## } MODULE
