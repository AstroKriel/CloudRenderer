## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import NamedTuple

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer.domain_types import Domain
from cloud_renderer.grid_types import AirArray

##
## === GLOBAL PARAMS
##

GRAVITY_M_PER_S2: float = 9.81
HEAT_CAPACITY_J_PER_KG_K: float = 1004.0  # of dry air at constant pressure, in J/kg/K
GAS_CONSTANT_J_PER_KG_K: float = 287.0  # of dry air, in J/kg/K
REFERENCE_PRESSURE_PA: float = 1.0e5
## water vapour is lighter than air, so moist air is as light as dry air that is this much warmer, per unit of vapour
VIRTUAL_TEMPERATURE_FACTOR: float = 0.608

##
## === DATA TYPES
##


class DensityProfile(NamedTuple):
    """
    How heavy still air is, in kg/m^3, from the ground up. Air gets thinner with height, so rising air has to spread out.

    Fields
    ---
    - `cells_kg_per_m3`:
        In the middle of each layer of cells.

    - `faces_kg_per_m3`:
        Between the layers, including the ground and the top; there is one more of these.
    """

    cells_kg_per_m3: AirArray
    faces_kg_per_m3: AirArray


def compute_density_profile(
    densities_kg_per_m3: AirArray,
) -> DensityProfile:
    """Find the densities between the layers; no air crosses the ground and the top, so those just repeat a layer."""
    padded_densities = numpy.pad(
        densities_kg_per_m3,
        1,
        mode="edge",
    )
    return DensityProfile(
        cells_kg_per_m3=densities_kg_per_m3,
        faces_kg_per_m3=numpy.asarray(
            0.5 * (padded_densities[1:] + padded_densities[:-1]),
            dtype=densities_kg_per_m3.dtype,
        ),
    )


@dataclass(frozen=True)
class Atmosphere:
    """
    The still air that a cloud grows in; each profile has one value per layer of cells, from the ground up.

    Fields
    ---
    - `heights_m`:
        The middle of each layer above the ground, in m.

    - `potential_temperature_k`:
        Potential temperature, in K: the temperature that air would have at a pressure of 1000 hPa.

    - `total_water_kg_per_kg`:
        Water vapour, in kg per kg of air.

    - `temperature_ratio`:
        The temperature divided by the potential temperature, also called the Exner function.

    - `pressure_pa`:
        In Pa.

    - `densities_kg_per_m3`:
        The mass of the air per volume, in kg/m^3.
    """

    domain: Domain
    heights_m: FloatArray
    potential_temperature_k: FloatArray
    total_water_kg_per_kg: FloatArray
    temperature_ratio: FloatArray
    pressure_pa: FloatArray
    densities_kg_per_m3: FloatArray

    @property
    def virtual_potential_temperature_k(
        self,
    ) -> FloatArray:
        """The potential temperature of dry air that is just as light."""
        return self.potential_temperature_k * (1.0 + VIRTUAL_TEMPERATURE_FACTOR * self.total_water_kg_per_kg)


@dataclass(frozen=True)
class Sounding:
    """
    Potential temperature and vapour at a few heights, with straight lines between them.

    Fields
    ---
    - `heights_m`, `potential_temperature_k`, `total_water_kg_per_kg`:
        In m, K, and kg per kg of air.

    - `surface_pressure_pa`:
        In Pa.
    """

    heights_m: tuple[float, ...]
    potential_temperature_k: tuple[float, ...]
    total_water_kg_per_kg: tuple[float, ...]
    surface_pressure_pa: float = 101_500.0


##
## === ATMOSPHERE
##

## a warm summer afternoon: mixed air below, a layer where rising cloud stays warmer than its surroundings,
## and a warm lid on top; made up to look typical, not measured
FAIR_WEATHER: Sounding = Sounding(
    heights_m=(0.0, 600.0, 2200.0, 2700.0, 6000.0),
    potential_temperature_k=(299.0, 299.0, 304.0, 310.0, 325.0),
    total_water_kg_per_kg=(15.0e-3, 14.5e-3, 9.0e-3, 4.0e-3, 1.0e-3),
)


def compute_hydrostatic_atmosphere(
    *,
    potential_temperature_k: FloatArray,
    total_water_kg_per_kg: FloatArray,
    surface_pressure_pa: float,
    domain: Domain,
) -> Atmosphere:
    """Compute the atmosphere at rest, in which the pressure of each layer holds up the air above it (hydrostatic balance)."""
    virtual_potential_temperature_k = potential_temperature_k * (
        1.0 + VIRTUAL_TEMPERATURE_FACTOR * total_water_kg_per_kg
    )
    surface_temperature_ratio = (surface_pressure_pa /
                                 REFERENCE_PRESSURE_PA)**(GAS_CONSTANT_J_PER_KG_K / HEAT_CAPACITY_J_PER_KG_K)
    ## balance of weight and pressure: d(temperature ratio)/dz = -gravity / (heat capacity * virtual potential temperature)
    temperature_ratio_drops = (
        GRAVITY_M_PER_S2 * domain.cell_widths_m[2] / HEAT_CAPACITY_J_PER_KG_K /
        virtual_potential_temperature_k
    )
    temperature_ratio = (
        surface_temperature_ratio - numpy.cumsum(temperature_ratio_drops) + 0.5 * temperature_ratio_drops
    )
    pressure_pa = REFERENCE_PRESSURE_PA * temperature_ratio**(
        HEAT_CAPACITY_J_PER_KG_K / GAS_CONSTANT_J_PER_KG_K
    )
    return Atmosphere(
        domain=domain,
        heights_m=compute_layer_heights(domain),
        potential_temperature_k=potential_temperature_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        temperature_ratio=temperature_ratio,
        pressure_pa=pressure_pa,
        densities_kg_per_m3=pressure_pa /
        (GAS_CONSTANT_J_PER_KG_K * potential_temperature_k * temperature_ratio),
    )


def compute_layer_heights(
    domain: Domain,
) -> FloatArray:
    """Compute the height of the middle of each layer of cells."""
    num_cells_z = domain.num_cells[2]
    return numpy.linspace(0.5, num_cells_z - 0.5, num_cells_z) * domain.cell_widths_m[2]


def generate_atmosphere(
    sounding: Sounding,
    *,
    domain: Domain,
) -> Atmosphere:
    """Read a sounding at the height of each layer of cells."""
    heights_m = compute_layer_heights(domain)
    is_too_tall = heights_m[-1] > sounding.heights_m[-1]
    if is_too_tall:
        raise ValueError(
            f"the grid reaches {heights_m[-1]:.0f} m, but `sounding` stops at {sounding.heights_m[-1]:.0f} m.",
        )
    return compute_hydrostatic_atmosphere(
        potential_temperature_k=numpy.interp(heights_m, sounding.heights_m, sounding.potential_temperature_k),
        total_water_kg_per_kg=numpy.interp(heights_m, sounding.heights_m, sounding.total_water_kg_per_kg),
        surface_pressure_pa=sounding.surface_pressure_pa,
        domain=domain,
    )


## } MODULE
