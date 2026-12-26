## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy
from hlidskjalf.scene_types import FloatArray

##
## === GLOBAL PARAMS
##

GRAVITY: float = 9.81  # m/s^2
HEAT_CAPACITY: float = 1004.0  # of dry air at constant pressure, in J/kg/K
GAS_CONSTANT: float = 287.0  # of dry air, in J/kg/K
REFERENCE_PRESSURE: float = 1.0e5  # Pa
## water vapour is lighter than air, so moist air is as light as dry air that is this much warmer, per unit of vapour
VAPOUR_LIGHTNESS: float = 0.608

##
## === ATMOSPHERE
##


@dataclass(frozen=True)
class Atmosphere:
    """
    The still air that a cloud grows in; each profile has one value per layer of cells, from the ground up.

    Fields
    ---
    - `theta`:
        Potential temperature, in K: the temperature that air would have at a pressure of 1000 hPa.

    - `total_water`:
        Water vapour, in kg per kg of air.

    - `exner`:
        Multiply a potential temperature by this to get the temperature.

    - `pressure`:
        In Pa.
    """

    cell_width: float
    heights: FloatArray
    theta: FloatArray
    total_water: FloatArray
    exner: FloatArray
    pressure: FloatArray

    @property
    def virtual_theta(
        self,
    ) -> FloatArray:
        """The potential temperature of dry air that is just as light."""
        return self.theta * (1.0 + VAPOUR_LIGHTNESS * self.total_water)


@dataclass(frozen=True)
class Sounding:
    """
    Potential temperature and vapour at a few heights, with straight lines between them.

    Fields
    ---
    - `surface_pressure`:
        In Pa.
    """

    heights: tuple[float, ...]
    theta: tuple[float, ...]
    total_water: tuple[float, ...]
    surface_pressure: float = 101_500.0


## a warm summer afternoon: mixed air below, a layer where rising cloud stays warmer than its surroundings,
## and a warm lid on top; made up to look typical, not measured
FAIR_WEATHER: Sounding = Sounding(
    heights=(0.0, 600.0, 2200.0, 2700.0, 6000.0),
    theta=(299.0, 299.0, 304.0, 310.0, 325.0),
    total_water=(15.0e-3, 14.5e-3, 9.0e-3, 4.0e-3, 1.0e-3),
)


def make_atmosphere(
    sounding: Sounding,
    *,
    num_cells_z: int,
    cell_width: float,
) -> Atmosphere:
    """Work out the pressure from the weight of the air above, for air that is at rest."""
    heights: FloatArray = numpy.linspace(0.5, num_cells_z - 0.5, num_cells_z) * cell_width
    if heights[-1] > sounding.heights[-1]:
        raise ValueError(
            f"the grid reaches {heights[-1]:.0f} m, but `sounding` stops at {sounding.heights[-1]:.0f} m.",
        )
    theta = numpy.interp(heights, sounding.heights, sounding.theta)
    total_water = numpy.interp(heights, sounding.heights, sounding.total_water)
    virtual_theta = theta * (1.0 + VAPOUR_LIGHTNESS * total_water)
    surface_exner = (sounding.surface_pressure / REFERENCE_PRESSURE)**(GAS_CONSTANT / HEAT_CAPACITY)
    ## balance of weight and pressure: d(exner)/dz = -gravity / (heat capacity * virtual theta)
    exner_drops = GRAVITY * cell_width / HEAT_CAPACITY / virtual_theta
    exner = surface_exner - numpy.cumsum(exner_drops) + 0.5 * exner_drops
    return Atmosphere(
        cell_width=cell_width,
        heights=heights,
        theta=theta,
        total_water=total_water,
        exner=exner,
        pressure=REFERENCE_PRESSURE * exner**(HEAT_CAPACITY / GAS_CONSTANT),
    )


## } MODULE
