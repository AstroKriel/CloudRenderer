## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import functools

from dataclasses import dataclass

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import generate_landscapes
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.cloud_types import Lighting
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_landscapes import Landscape
from cloud_renderer.rolling_domain_types import RollingDomain

##
## === GLOBAL PARAMS
##

## a cell takes the average of this many points along each side, because it can hold several types of ground
NUM_POINTS_PER_CELL: int = 4
## the part of the sunlight that comes straight from the sun; the rest comes from the whole sky, on every slope alike
DIRECT_LIGHT_FRACTION: float = 0.8
NUM_REFERENCE_POINTS: int = 40_000
## how far those points are spread, in hills
REFERENCE_WIDTH: float = 400.0

##
## === DATA TYPES
##


@dataclass(frozen=True)
class GroundType:
    """
    How one type of ground passes on the energy of the sun during the day.

    Fields
    ---
    - `relative_energy`:
        How much goes into the air at all, as heat and as vapour together, relative to grass. The rest is reflected, glows back to the sky, or is stored in the ground.

    - `bowen_ratio`:
        The heat that goes into the air divided by the energy that goes into evaporating water.
    """

    relative_energy: float
    bowen_ratio: float

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "relative_energy",
                "bowen_ratio",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=True,
            )

    @property
    def relative_heating(
        self,
    ) -> float:
        return self.relative_energy * self.bowen_ratio / (1.0 + self.bowen_ratio)

    @property
    def relative_evaporation(
        self,
    ) -> float:
        return self.relative_energy / (1.0 + self.bowen_ratio)


## the Bowen ratios of plants are averages or typical values by day in summer, from the 27 sites of
## Wilson et al. (2002), Water Resour. Res. 38(12), doi:10.1029/2001WR000989; that of lakes is within the 0.04 to 0.69
## of the 45 lakes of Woolway et al. (2018), Limnol. Oceanogr. 63, 2436; and that of rock, which has no typical value,
## is within the 2.73 to 3.11 of the driest land in Tibet, from Deng et al. (2024), Agric. For. Meteorol. 356, 110186.
## The energy shares are rough guesses: forest is darker than grass, rock is brighter and hotter, and a lake stores most
## of the energy
WATER: GroundType = GroundType(
    relative_energy=0.3,
    bowen_ratio=0.15,
)
GRASS: GroundType = GroundType(
    relative_energy=1.0,
    bowen_ratio=0.5,
)
BROADLEAF: GroundType = GroundType(
    relative_energy=1.1,
    bowen_ratio=0.42,
)
CONIFER: GroundType = GroundType(
    relative_energy=1.15,
    bowen_ratio=1.07,
)
ROCK: GroundType = GroundType(
    relative_energy=0.8,
    bowen_ratio=3.0,
)
## in the order of `generate_landscapes.GroundFractions`
GROUND_TYPES: tuple[GroundType, ...] = (WATER, GRASS, BROADLEAF, CONIFER, ROCK)


@dataclass(frozen=True)
class LandscapeHeating:
    """
    A landscape that warms and moistens the air unevenly.

    Fields
    ---
    - `light_direction`:
        The unit vector towards the sun. Slopes that face it get more energy.

    - `contrast`:
        How much of the difference between types of ground and between slopes the air feels: 0 warms it evenly, and 1 takes the values of `GROUND_TYPES` as they are. Those are for sunny weather without wind. Real wind, and shadows of clouds on the ground, neither of which is simulated, even things out, so the default is in between.

    - `rolling_domain`:
        If the landscape passes by, this says how. Leave it out for a landscape that stays where it is.
    """

    landscape: Landscape
    light_direction: Vector = Lighting().light_direction
    contrast: float = 0.5
    rolling_domain: RollingDomain | None = None

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_in_bounds(
            param=self.contrast,
            param_name="contrast",
            min_value=0.0,
            max_value=1.0,
        )
        validate_types.ensure_tuple_of_numbers(
            param=self.light_direction,
            param_name="light_direction",
            seq_length=3,
        )
        if self.light_direction[2] <= 0.0:
            raise ValueError(
                "`light_direction` must point upwards, because the ground has no sunlight otherwise.",
            )


##
## === LANDSCAPE TO RELATIVE RATES
##


@numba.njit(error_model="numpy")
def _compute_point_rates(
    x: float,
    y: float,
    hill_width_m: float,
    hill_height_m: float,
    forest_width_m: float,
    seed: int,
    forest_edge: float,
    light_direction: Vector,
    relative_heatings: tuple[float, ...],
    relative_evaporations: tuple[float, ...],
) -> tuple[float, float]:
    """Compute how much heat and how much vapour one point gives off."""
    height = generate_landscapes.compute_height(x, y, hill_width_m, hill_height_m, seed)
    if height <= 0.0:
        return relative_heatings[0], relative_evaporations[0]
    else:
        step = generate_landscapes.SLOPE_DISTANCE_M
        slope_x = (
            generate_landscapes.compute_height(x + step, y, hill_width_m, hill_height_m, seed) - height
        ) / step
        slope_y = (
            generate_landscapes.compute_height(x, y + step, hill_width_m, hill_height_m, seed) - height
        ) / step
        ground_fractions = generate_landscapes.compute_ground_fractions(
            height,
            numpy.sqrt(slope_x**2 + slope_y**2),
            generate_landscapes.compute_forest_value(x, y, forest_width_m, seed),
            forest_edge,
            hill_height_m,
        )
        ## sunlight on a slope, per area seen from above, relative to flat ground; a steep slope that faces away has none
        light_x, light_y, light_z = light_direction
        direct_light = max(1.0 - (slope_x * light_x + slope_y * light_y) / light_z, 0.0)
        sunlight = 1.0 + DIRECT_LIGHT_FRACTION * (direct_light - 1.0)
        heating = 0.0
        evaporation = 0.0
        for type_index in range(len(relative_heatings)):
            heating += ground_fractions[type_index] * relative_heatings[type_index]
            evaporation += ground_fractions[type_index] * relative_evaporations[type_index]
        return sunlight * heating, sunlight * evaporation


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _average_rates(
    x_values: NDArray[numpy.float64],
    y_values: NDArray[numpy.float64],
    cell_width_x_m: float,
    cell_width_y_m: float,
    num_points_per_cell: int,
    hill_width_m: float,
    hill_height_m: float,
    forest_width_m: float,
    seed: int,
    forest_edge: float,
    light_direction: Vector,
    relative_heatings: tuple[float, ...],
    relative_evaporations: tuple[float, ...],
) -> NDArray[numpy.float64]:
    """Average over the points of each cell; shape (2, num_cells), with heat first and vapour second."""
    averages = numpy.empty((2, x_values.shape[0]))
    for cell_index in numba.prange(x_values.shape[0]):
        summed_heating, summed_evaporation = 0.0, 0.0
        for point_x in range(num_points_per_cell):
            for point_y in range(num_points_per_cell):
                heating, evaporation = _compute_point_rates(
                    x_values[cell_index] + cell_width_x_m * ((point_x + 0.5) / num_points_per_cell - 0.5),
                    y_values[cell_index] + cell_width_y_m * ((point_y + 0.5) / num_points_per_cell - 0.5),
                    hill_width_m,
                    hill_height_m,
                    forest_width_m,
                    seed,
                    forest_edge,
                    light_direction,
                    relative_heatings,
                    relative_evaporations,
                )
                summed_heating += heating
                summed_evaporation += evaporation
        averages[0, cell_index] = summed_heating / num_points_per_cell**2
        averages[1, cell_index] = summed_evaporation / num_points_per_cell**2
    return averages


def _compute_relative_rates(
    *,
    x_values: FloatArray,
    y_values: FloatArray,
    cell_width_x_m: float,
    cell_width_y_m: float,
    num_points_per_cell: int,
    landscape: Landscape,
    light_direction: Vector,
) -> FloatArray:
    return _average_rates(
        x_values,
        y_values,
        cell_width_x_m,
        cell_width_y_m,
        num_points_per_cell,
        landscape.hill_width_m,
        landscape.hill_height_m,
        landscape.forest_width_m,
        landscape.seed,
        generate_landscapes.find_forest_edge(landscape),
        light_direction,
        tuple(_ground_type.relative_heating for _ground_type in GROUND_TYPES),
        tuple(_ground_type.relative_evaporation for _ground_type in GROUND_TYPES),
    )


@functools.lru_cache(maxsize=16)
def _compute_reference_rates(
    *,
    landscape: Landscape,
    light_direction: Vector,
) -> tuple[float, float]:
    """Average the heat and the vapour over a landscape that is much larger than any region."""
    positions = numpy.random.default_rng(0).uniform(
        -0.5 * REFERENCE_WIDTH * landscape.hill_width_m,
        0.5 * REFERENCE_WIDTH * landscape.hill_width_m,
        size=(2, NUM_REFERENCE_POINTS),
    )
    relative_rates = _compute_relative_rates(
        x_values=positions[0],
        y_values=positions[1],
        cell_width_x_m=0.0,
        cell_width_y_m=0.0,
        num_points_per_cell=1,
        landscape=landscape,
        light_direction=light_direction,
    )
    return float(numpy.mean(relative_rates[0])), float(numpy.mean(relative_rates[1]))


##
## === RELATIVE RATES TO FORCING
##


def _compute_landscape_positions(
    *,
    landscape_heating: LandscapeHeating,
    domain: Domain,
    sim_time_s: float,
) -> FloatArray:
    """
    Compute which place in the landscape is below each column of cells along x.

    In a rolling scene, a column that leaves the view goes on to the landscape that comes into view next. So it has all of the ghost zone to get used to that landscape before it can be seen.
    """
    cell_width_m = domain.cell_widths_m[0]
    positions = cell_width_m * (numpy.arange(domain.num_cells[0], dtype=numpy.float64) + 0.5)
    rolling_domain = landscape_heating.rolling_domain
    if rolling_domain is None:
        return positions - 0.5 * domain.extents_m[0]
    else:
        if domain != rolling_domain.air_domain:
            raise ValueError(
                "`domain` must be the `air_domain` of the rolling domain that the landscape is in.",
            )
        passed_distance_m = rolling_domain.speed_m_per_s * sim_time_s
        num_rounds = numpy.ceil((passed_distance_m - positions) / domain.extents_m[0])
        return positions + num_rounds * domain.extents_m[0] - 0.5 * rolling_domain.view_domain.extents_m[0]


def generate_heat_from_landscape(
    forcing: Forcing,
    *,
    landscape_heating: LandscapeHeating,
    domain: Domain,
    sim_time_s: float = 0.0,
) -> Forcing:
    """
    Generate the heat and the vapour that rise from the landscape below each cell; the rest of `forcing` stays the same.

    Averaged over a very large landscape, they are what `forcing` says. A region with many lakes gets less heat than that, and one with many forests and rocks more.
    """
    landscape_positions = _compute_landscape_positions(
        landscape_heating=landscape_heating,
        domain=domain,
        sim_time_s=sim_time_s,
    )
    num_cells_x, num_cells_y, _ = domain.num_cells
    cell_width_x_m, cell_width_y_m, _ = domain.cell_widths_m
    y_centers = cell_width_y_m * (numpy.arange(num_cells_y, dtype=numpy.float64) +
                                  0.5) - 0.5 * domain.extents_m[1]
    relative_rates = _compute_relative_rates(
        x_values=numpy.repeat(landscape_positions, num_cells_y),
        y_values=numpy.tile(y_centers, num_cells_x),
        cell_width_x_m=cell_width_x_m,
        cell_width_y_m=cell_width_y_m,
        num_points_per_cell=NUM_POINTS_PER_CELL,
        landscape=landscape_heating.landscape,
        light_direction=landscape_heating.light_direction,
    ).reshape(2, num_cells_x, num_cells_y)
    average_heating, average_evaporation = _compute_reference_rates(
        landscape=landscape_heating.landscape,
        light_direction=landscape_heating.light_direction,
    )
    contrast = landscape_heating.contrast
    heating_factors = 1.0 + contrast * (relative_rates[0] / average_heating - 1.0)
    evaporation_factors = 1.0 + contrast * (relative_rates[1] / average_evaporation - 1.0)
    return dataclasses.replace(
        forcing,
        ground_heating_w_per_m2=forcing.ground_heating_w_per_m2 * heating_factors,
        ground_evaporation_w_per_m2=forcing.ground_evaporation_w_per_m2 * evaporation_factors,
    )


## } MODULE
