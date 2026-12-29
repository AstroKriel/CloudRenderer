## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import (
    condense_water,
    make_atmospheres,
    remove_divergence,
    start_bubbles,
)
from cloud_renderer.air_types import AirState, Velocity
from cloud_renderer.domain_types import Domain
from cloud_renderer.drive_air import Drive
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.start_bubbles import Bubble

##
## === DATA TYPES
##


@dataclass(frozen=True)
class CloudConditions:
    """
    The physical conditions that a cloud grows in; what kind of cloud appears follows from them.

    From the ground up, the air has a mixed layer, a layer that clouds grow through, and a warm lid. To change one condition of a type below, use `dataclasses.replace(TOWERS, wind_shear=0.004)`.

    Fields
    ---
    - `surface_theta`, `surface_water`:
        Potential temperature in K and vapour in kg per kg of air, both the same throughout the mixed layer. Together they set the height of the cloud base.

    - `mixed_depth`:
        How deep the layer that the sun has stirred is, in m.

    - `theta_gradient`:
        How quickly potential temperature rises with height above the mixed layer, in K/m. This is the stability of the air. Condensing warms rising cloud by just under 0.006 K/m, and by less where dry air mixes in. With a much smaller gradient, the cloud stays warmer than its surroundings and shoots up; with a larger one, it soon stops.

    - `humidity`:
        The relative humidity above the mixed layer, from 0 to 1. Dry air evaporates the edges of a cloud as it mixes in.

    - `lid_height`, `lid_strength`:
        Where a warm layer stops the clouds, in m, and how much warmer it is, in K.

    - `wind_shear`:
        How much faster the wind along x blows for each metre of height, in 1/s. The view moves with the average wind.

    - `surface_pressure`:
        In Pa.

    - `ground_heating`, `ground_evaporation`, `recovery_time`:
        What keeps clouds coming, once `make_drive` puts it to work, in W/m^2, W/m^2, and s; see `Drive`.

    - `bubble`:
        The warm air that sets off a single cloud.
    """

    surface_theta: float = 299.0
    surface_water: float = 15.5e-3
    mixed_depth: float = 700.0
    theta_gradient: float = 4.5e-3
    humidity: float = 0.8
    lid_height: float = 3000.0
    lid_strength: float = 6.0
    wind_shear: float = 0.0
    surface_pressure: float = 101_500.0
    ground_heating: float = 120.0
    ground_evaporation: float = 350.0
    recovery_time: float = 3600.0
    bubble: Bubble = Bubble(
        center_height=450.0,
        radius=550.0,
        extra_theta=0.8,
        extra_water=1.2e-3,
        unevenness=0.4,
    )

    def __post_init__(
        self,
    ) -> None:
        if not 0.0 <= self.humidity < 1.0:
            raise ValueError(f"`humidity` must be at least 0 and below 1; got {self.humidity}.")
        if not 0.0 < self.mixed_depth < self.lid_height:
            raise ValueError(
                "`mixed_depth` must be above 0 and below `lid_height`;"
                f" got {self.mixed_depth} and {self.lid_height}.",
            )


##
## === TYPES OF CLOUD
##

## these differ in how stable the air is; the values are chosen to look typical, not taken from soundings
SMALL_PUFFS: CloudConditions = CloudConditions(theta_gradient=6.5e-3)  # cumulus humilis
HEAPS: CloudConditions = CloudConditions(theta_gradient=4.5e-3)  # cumulus mediocris
## towers pump up so much water that they need drier air around them, or they soon cover the whole sky
TOWERS: CloudConditions = CloudConditions(  # cumulus congestus
    theta_gradient=3.0e-3,
    humidity=0.6,
)

CLOUD_TYPES: dict[str, CloudConditions] = {
    "small_puffs": SMALL_PUFFS,
    "heaps": HEAPS,
    "towers": TOWERS,
}

##
## === CONDITIONS TO AIR
##

LID_THICKNESS: float = 300.0  # m
THETA_UNEVENNESS: float = 0.1  # K
## in a narrower region, the sides visibly hold clouds back: at 1600 m, `HEAPS` only reach two thirds of their height
MIN_WIDTH: float = 3000.0  # m
## a careful choice, not a measured limit
MAX_CELL_RATIO: float = 2.0
## 32-bit numbers have about seven digits; what they round off is tiny next to what a grid of 100 m cells leaves out,
## and the computer gets through twice as many at a time
AIR_NUMBER_TYPE: type[numpy.float32] | type[numpy.float64] = numpy.float32


def describe_distortions(
    conditions: CloudConditions,
    *,
    domain: Domain,
) -> list[str]:
    """
    Say in which ways a region can be simulated but may distort the clouds, one sentence each; empty if there are none.

    A region that is one cell deep along y is two-dimensional on purpose, so its depth is left alone.
    """
    distortions: list[str] = []
    is_flat = domain.num_cells[1] == 1
    if is_flat:
        width = domain.extents[0]
        cell_widths = (domain.cell_widths[0], domain.cell_widths[2])
    else:
        width = min(domain.extents[:2])
        cell_widths = domain.cell_widths
    if width < MIN_WIDTH:
        distortions.append(
            f"the region is only {width:.0f} m wide, so its sides may hold the clouds back; use at least"
            f" {MIN_WIDTH:.0f} m.",
        )
    ## rounding should not tip a ratio of exactly 2 over the limit
    cell_ratio = round(max(cell_widths) / min(cell_widths), 6)
    if cell_ratio > MAX_CELL_RATIO:
        distortions.append(
            f"the longest side of a cell is {cell_ratio:.1f} times the shortest, which may distort the clouds; use at"
            f" most {MAX_CELL_RATIO:.0f}.",
        )
    lid_top = conditions.lid_height + LID_THICKNESS
    if domain.extents[2] < lid_top:
        distortions.append(
            f"the region is only {domain.extents[2]:.0f} m tall, so tall clouds may hit the top; the warm layer that"
            f" should stop them ends at {lid_top:.0f} m.",
        )
    return distortions


def _compute_theta(
    *,
    conditions: CloudConditions,
    heights: FloatArray,
) -> FloatArray:
    heights_above_mixed = numpy.maximum(heights - conditions.mixed_depth, 0.0)
    lid_fractions = numpy.clip((heights - conditions.lid_height) / LID_THICKNESS, 0.0, 1.0)
    return (
        conditions.surface_theta + conditions.theta_gradient * heights_above_mixed +
        conditions.lid_strength * lid_fractions
    )


def make_atmosphere(
    conditions: CloudConditions,
    *,
    domain: Domain,
) -> Atmosphere:
    """Work out the still air for some conditions; raise if the air would already be cloudy before anything rises."""
    heights = make_atmospheres.compute_layer_heights(domain)
    if not heights[0] < conditions.mixed_depth:
        raise ValueError(
            f"the cells are too tall for a mixed layer of {conditions.mixed_depth} m; the middle of the lowest one is"
            f" at {heights[0]} m. Use more cells along z.",
        )
    theta = _compute_theta(
        conditions=conditions,
        heights=heights,
    )
    ## vapour changes the pressure by so little that dry air is close enough for the humidity
    dry_atmosphere = make_atmospheres.balance_atmosphere(
        theta=theta,
        total_water=numpy.zeros_like(theta),
        surface_pressure=conditions.surface_pressure,
        domain=domain,
    )
    saturation_water = numpy.array(
        [
            condense_water.compute_saturation_water(_temperature, _pressure)
            for _temperature, _pressure in zip(
                theta * dry_atmosphere.exner,
                dry_atmosphere.pressure,
                strict=True,
            )
        ],
    )
    total_water = numpy.where(
        heights < conditions.mixed_depth,
        conditions.surface_water,
        numpy.minimum(conditions.humidity * saturation_water, conditions.surface_water),
    )
    is_cloudy = bool(numpy.any(total_water >= saturation_water))
    if is_cloudy:
        raise ValueError(
            "the mixed layer is already cloudy at the top; lower `surface_water` or `mixed_depth`,"
            " or raise `surface_theta`.",
        )
    return make_atmospheres.balance_atmosphere(
        theta=theta,
        total_water=total_water,
        surface_pressure=conditions.surface_pressure,
        domain=domain,
    )


def _compute_mean_wind(
    *,
    conditions: CloudConditions,
    heights: FloatArray,
) -> FloatArray:
    return conditions.wind_shear * (heights - numpy.mean(heights))


def make_drive(
    conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
) -> Drive:
    """Collect what keeps clouds coming, for `move_air.advance_until`."""
    return Drive(
        ground_heating=conditions.ground_heating,
        ground_evaporation=conditions.ground_evaporation,
        recovery_time=conditions.recovery_time,
        mean_wind=_compute_mean_wind(
            conditions=conditions,
            heights=atmosphere.heights,
        ),
    )


def start_air(
    conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> AirState:
    """Set the wind blowing, and put the warm bubble in the mixed layer."""
    state = start_bubbles.start_bubble(
        conditions.bubble,
        atmosphere=atmosphere,
        seed=seed,
    )
    wind = _compute_mean_wind(
        conditions=conditions,
        heights=atmosphere.heights,
    )
    return AirState(
        velocity=remove_divergence.remove_divergence(
            Velocity(
                x_faces=state.velocity.x_faces + wind,
                y_faces=state.velocity.y_faces,
                z_faces=state.velocity.z_faces,
            ),
            cell_widths=atmosphere.domain.cell_widths,
        ),
        liquid_theta=state.liquid_theta,
        total_water=state.total_water,
        time=state.time,
    ).convert_to(AIR_NUMBER_TYPE)


def start_uneven_air(
    conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> AirState:
    """
    Set the wind blowing, with no bubble; the mixed layer is only slightly uneven from cell to cell.

    Heat from the ground needs some unevenness to grow from. Perfectly even air would warm evenly, and never rise.
    """
    num_cells = atmosphere.domain.num_cells
    random_generator = numpy.random.default_rng(seed)
    theta_changes = numpy.where(
        atmosphere.heights < conditions.mixed_depth,
        THETA_UNEVENNESS * random_generator.normal(size=num_cells),
        0.0,
    )
    wind = _compute_mean_wind(
        conditions=conditions,
        heights=atmosphere.heights,
    )
    return AirState(
        velocity=Velocity(
            x_faces=numpy.broadcast_to(wind, num_cells).copy(),
            y_faces=numpy.zeros(num_cells),
            z_faces=numpy.zeros((num_cells[0], num_cells[1], num_cells[2] + 1)),
        ),
        liquid_theta=atmosphere.theta + theta_changes,
        total_water=numpy.broadcast_to(atmosphere.total_water, num_cells).copy(),
        time=0.0,
    ).convert_to(AIR_NUMBER_TYPE)


## } MODULE
