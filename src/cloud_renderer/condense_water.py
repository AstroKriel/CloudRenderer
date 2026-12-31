## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numba
import numpy

## personal
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import generate_atmospheres
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.grid_types import AirArray

##
## === GLOBAL PARAMS
##

EVAPORATION_HEAT_J_PER_KG: float = 2.5e6  # released when water vapour condenses, in J/kg
FREEZING_HEAT_J_PER_KG: float = 3.34e5  # released when droplets freeze, in J/kg
MASS_RATIO: float = 0.622  # of a water molecule to an average one in dry air
HEATING_PER_WATER_K: float = EVAPORATION_HEAT_J_PER_KG / generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K
HEATING_PER_FROZEN_WATER_K: float = FREEZING_HEAT_J_PER_KG / generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K
MELTING_TEMPERATURE_K: float = 273.15
## clouds are all ice once it is this much colder; droplets without any dust hold out until about -38 C
MIXED_PHASE_RANGE_K: float = 30.0
MAX_NEWTON_STEPS: int = 30
NUM_WARMING_STEPS: int = 3
MAX_TEMPERATURE_ERROR_K: float = 1e-6

##
## === SATURATION
##


@numba.njit(error_model="numpy")
def compute_ice_fraction(
    temperature_k: float,
) -> float:
    """
    Compute which part of a cloud is ice.

    Droplets do not freeze at once below 0 C, since most need a speck of dust to start them. So the two are mixed over a range of temperatures, with more and more ice as it gets colder.
    """
    return min(max((MELTING_TEMPERATURE_K - temperature_k) / MIXED_PHASE_RANGE_K, 0.0), 1.0)


@numba.njit(error_model="numpy")
def compute_heating_per_water(
    temperature_k: float,
) -> float:
    """Compute how much warmer air gets, in K, for each kg of vapour per kg of air that turns into cloud; ice adds the heat of freezing."""
    return HEATING_PER_WATER_K + HEATING_PER_FROZEN_WATER_K * compute_ice_fraction(temperature_k)


@numba.njit(error_model="numpy")
def compute_saturation_water(
    temperature_k: float,
    pressure_pa: float,
) -> float:
    """
    Compute the most vapour that air can hold next to cloud, in kg per kg of air.

    It doubles for every 10 K or so, which is why rising, cooling air makes cloud. Ice holds on to its molecules more tightly than liquid does, so air can hold less next to ice. The vapour pressures are from Bolton (1980), Mon. Weather Rev. 108, 1046, next to liquid, and from Alduchov & Eskridge (1996), J. Appl. Meteorol. 35, 601, next to ice.
    """
    ice_fraction = compute_ice_fraction(temperature_k)
    liquid_pressure = 611.2 * numpy.exp(17.67 * (temperature_k - 273.15) / (temperature_k - 29.65))
    ice_pressure = 611.21 * numpy.exp(22.587 * (temperature_k - 273.15) / (temperature_k + 0.71))
    vapour_pressure = (1.0 - ice_fraction) * liquid_pressure + ice_fraction * ice_pressure
    return MASS_RATIO * vapour_pressure / (pressure_pa - (1.0 - MASS_RATIO) * vapour_pressure)


def compute_saturation_profile(
    *,
    temperatures_k: FloatArray,
    pressures_pa: FloatArray,
) -> FloatArray:
    """Compute the most vapour that the air of each layer can hold, in kg per kg of air."""
    return numpy.array(
        [
            compute_saturation_water(_temperature_k, _pressure_pa)
            for _temperature_k, _pressure_pa in zip(temperatures_k, pressures_pa, strict=True)
        ],
    )


@numba.njit(error_model="numpy")
def compute_condensed_water(
    liquid_temperature_k: float,
    total_water_kg_per_kg: float,
    pressure_pa: float,
) -> float:
    """
    Compute how much of the water is cloud, given the temperature that the air would have with none.

    Condensing warms the air, and warmer air holds more vapour. Newton's method finds the temperature where the two agree.
    """
    is_clear = total_water_kg_per_kg <= compute_saturation_water(liquid_temperature_k, pressure_pa)
    if is_clear:
        return 0.0
    else:
        temperature_k = liquid_temperature_k
        for _ in range(MAX_NEWTON_STEPS):
            saturation_water_kg_per_kg = compute_saturation_water(temperature_k, pressure_pa)
            ## the slope over liquid is close enough to the one over ice to home in on the answer
            saturation_slope = saturation_water_kg_per_kg * 17.67 * 243.5 / (temperature_k - 29.65)**2
            heating_per_water_k = compute_heating_per_water(temperature_k)
            excess = liquid_temperature_k + heating_per_water_k * (
                total_water_kg_per_kg - saturation_water_kg_per_kg
            ) - temperature_k
            temperature_step = excess / (1.0 + heating_per_water_k * saturation_slope)
            temperature_k += temperature_step
            has_converged = abs(temperature_step) < MAX_TEMPERATURE_ERROR_K
            if has_converged:
                break
        return max((temperature_k - liquid_temperature_k) / compute_heating_per_water(temperature_k), 0.0)


@numba.njit(error_model="numpy")
def compute_temperature(
    liquid_temperature_k: float,
    cloud_water_kg_per_kg: float,
) -> float:
    """Compute the temperature of air that holds some cloud, given what it would be with none."""
    temperature_k = liquid_temperature_k
    ## how much of the cloud is ice depends on the answer, but only weakly
    for _ in range(NUM_WARMING_STEPS):
        temperature_k = liquid_temperature_k + compute_heating_per_water(
            temperature_k,
        ) * cloud_water_kg_per_kg
    return temperature_k


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_cell_cloud_water(
    liquid_potential_temperature_k: AirArray,
    total_water_kg_per_kg: AirArray,
    temperature_ratio: AirArray,
    pressure_pa: AirArray,
) -> AirArray:
    num_cells_x, num_cells_y, num_cells_z = liquid_potential_temperature_k.shape
    cloud_water_kg_per_kg = numpy.empty_like(liquid_potential_temperature_k)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                cloud_water_kg_per_kg[index_x, index_y, index_z] = compute_condensed_water(
                    liquid_potential_temperature_k[index_x, index_y, index_z] * temperature_ratio[index_z],
                    total_water_kg_per_kg[index_x, index_y, index_z],
                    pressure_pa[index_z],
                )
    return cloud_water_kg_per_kg


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _compute_cell_buoyancy(
    liquid_potential_temperature_k: AirArray,
    total_water_kg_per_kg: AirArray,
    cloud_water_kg_per_kg: AirArray,
    temperature_ratio: AirArray,
    virtual_potential_temperature_k: AirArray,
) -> AirArray:
    num_cells_x, num_cells_y, num_cells_z = liquid_potential_temperature_k.shape
    buoyancy = numpy.empty_like(liquid_potential_temperature_k)
    for index_x in numba.prange(num_cells_x):
        for index_y in range(num_cells_y):
            for index_z in range(num_cells_z):
                cloud_water = cloud_water_kg_per_kg[index_x, index_y, index_z]
                vapour = total_water_kg_per_kg[index_x, index_y, index_z] - cloud_water
                potential_temperature_k = compute_temperature(
                    liquid_potential_temperature_k[index_x, index_y, index_z] * temperature_ratio[index_z],
                    cloud_water,
                ) / temperature_ratio[index_z]
                virtual_factor = 1.0 + generate_atmospheres.VIRTUAL_TEMPERATURE_FACTOR * vapour - cloud_water
                buoyancy[index_x, index_y, index_z] = generate_atmospheres.GRAVITY_M_PER_S2 * (
                    potential_temperature_k * virtual_factor / virtual_potential_temperature_k[index_z] - 1.0
                )
    return buoyancy


##
## === CLOUD WATER AND BUOYANCY
##


def compute_cloud_water(
    *,
    liquid_potential_temperature_k: AirArray,
    total_water_kg_per_kg: AirArray,
    atmosphere: Atmosphere,
) -> AirArray:
    """Compute the water in each cell that is cloud, as droplets or as ice, in kg per kg of air."""
    return _compute_cell_cloud_water(
        liquid_potential_temperature_k=liquid_potential_temperature_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        temperature_ratio=atmosphere.temperature_ratio.astype(liquid_potential_temperature_k.dtype),
        pressure_pa=atmosphere.pressure_pa.astype(liquid_potential_temperature_k.dtype),
    )


def compute_buoyancy(
    *,
    liquid_potential_temperature_k: AirArray,
    total_water_kg_per_kg: AirArray,
    cloud_water_kg_per_kg: AirArray,
    atmosphere: Atmosphere,
) -> AirArray:
    """
    Compute the upward push on each cell, in m/s^2.

    Three things count: warm air is light, vapour is lighter than air, and droplets and ice are dead weight.
    """
    return _compute_cell_buoyancy(
        liquid_potential_temperature_k=liquid_potential_temperature_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        cloud_water_kg_per_kg=cloud_water_kg_per_kg,
        temperature_ratio=atmosphere.temperature_ratio.astype(liquid_potential_temperature_k.dtype),
        virtual_potential_temperature_k=atmosphere.virtual_potential_temperature_k.astype(
            liquid_potential_temperature_k.dtype,
        ),
    )


## } MODULE
