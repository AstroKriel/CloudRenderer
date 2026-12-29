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

    From the ground up, the air has a mixed layer, a layer that clouds grow through, and a warm lid. To change one condition of a type below, use `dataclasses.replace(TOWERS, wind_shear_per_s=0.004)`.

    Fields
    ---
    - `surface_theta_k`, `surface_water_kg_per_kg`:
        Potential temperature in K and vapour in kg per kg of air, both the same throughout the mixed layer. Together they set the height of the cloud base.

    - `mixed_depth_m`:
        How deep the layer that the sun has stirred is, in m.

    - `theta_gradient_k_per_m`:
        How quickly potential temperature rises with height above the mixed layer, in K/m. This is the stability of the air. Condensing warms rising cloud by just under 0.006 K/m, and by less where dry air mixes in. With a much smaller gradient, the cloud stays warmer than its surroundings and shoots up; with a larger one, it soon stops.

    - `humidity`:
        The relative humidity above the mixed layer, from 0 to 1. Dry air evaporates the edges of a cloud as it mixes in.

    - `lid_height_m`, `lid_strength_k`:
        Where a warm layer stops the clouds, in m, and how much warmer it is, in K.

    - `wind_shear_per_s`:
        How much faster the wind along x blows for each metre of height, in 1/s. The view moves with the average wind.

    - `surface_pressure_pa`:
        In Pa.

    - `ground_heating_w_per_m2`, `ground_evaporation_w_per_m2`, `recovery_time_seconds`:
        What keeps clouds coming, once `make_drive` puts it to work, in W/m^2, W/m^2, and s; see `Drive`.

    - `bubble`:
        The warm air that sets off a single cloud.
    """

    surface_theta_k: float = 299.0
    surface_water_kg_per_kg: float = 15.5e-3
    mixed_depth_m: float = 700.0
    theta_gradient_k_per_m: float = 4.5e-3
    humidity: float = 0.8
    lid_height_m: float = 3000.0
    lid_strength_k: float = 6.0
    wind_shear_per_s: float = 0.0
    surface_pressure_pa: float = 101_500.0
    ground_heating_w_per_m2: float = 120.0
    ground_evaporation_w_per_m2: float = 350.0
    recovery_time_seconds: float = 3600.0
    bubble: Bubble = Bubble(
        center_height_m=450.0,
        radius_m=550.0,
        extra_theta_k=0.8,
        extra_water_kg_per_kg=1.2e-3,
        unevenness=0.4,
    )

    def __post_init__(
        self,
    ) -> None:
        if not 0.0 <= self.humidity < 1.0:
            raise ValueError(f"`humidity` must be at least 0 and below 1; got {self.humidity}.")
        if not 0.0 < self.mixed_depth_m < self.lid_height_m:
            raise ValueError(
                "`mixed_depth_m` must be above 0 and below `lid_height_m`;"
                f" got {self.mixed_depth_m} and {self.lid_height_m}.",
            )


##
## === TYPES OF CLOUD
##

## these differ in how stable the air is; the values are chosen to look typical, not taken from soundings
SMALL_PUFFS: CloudConditions = CloudConditions(theta_gradient_k_per_m=6.5e-3)  # cumulus humilis
HEAPS: CloudConditions = CloudConditions(theta_gradient_k_per_m=4.5e-3)  # cumulus mediocris
## towers pump up so much water that they need drier air around them, or they soon cover the whole sky
TOWERS: CloudConditions = CloudConditions(  # cumulus congestus
    theta_gradient_k_per_m=3.0e-3,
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

LID_THICKNESS_M: float = 300.0
THETA_UNEVENNESS_K: float = 0.1
## in a narrower region, the sides visibly hold clouds back: at 1600 m, `HEAPS` only reach two thirds of their height
MIN_WIDTH_M: float = 3000.0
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
        width = domain.extents_m[0]
        cell_widths_m = (domain.cell_widths_m[0], domain.cell_widths_m[2])
    else:
        width = min(domain.extents_m[:2])
        cell_widths_m = domain.cell_widths_m
    if width < MIN_WIDTH_M:
        distortions.append(
            f"the region is only {width:.0f} m wide, so its sides may hold the clouds back; use at least"
            f" {MIN_WIDTH_M:.0f} m.",
        )
    ## rounding should not tip a ratio of exactly 2 over the limit
    cell_ratio = round(max(cell_widths_m) / min(cell_widths_m), 6)
    if cell_ratio > MAX_CELL_RATIO:
        distortions.append(
            f"the longest side of a cell is {cell_ratio:.1f} times the shortest, which may distort the clouds; use at"
            f" most {MAX_CELL_RATIO:.0f}.",
        )
    lid_top_m = conditions.lid_height_m + LID_THICKNESS_M
    if domain.extents_m[2] < lid_top_m:
        distortions.append(
            f"the region is only {domain.extents_m[2]:.0f} m tall, so tall clouds may hit the top; the warm layer that"
            f" should stop them ends at {lid_top_m:.0f} m.",
        )
    return distortions


def _compute_theta(
    *,
    conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    heights_above_mixed = numpy.maximum(heights_m - conditions.mixed_depth_m, 0.0)
    lid_fractions = numpy.clip((heights_m - conditions.lid_height_m) / LID_THICKNESS_M, 0.0, 1.0)
    return (
        conditions.surface_theta_k + conditions.theta_gradient_k_per_m * heights_above_mixed +
        conditions.lid_strength_k * lid_fractions
    )


def make_atmosphere(
    conditions: CloudConditions,
    *,
    domain: Domain,
) -> Atmosphere:
    """Work out the still air for some conditions; raise if the air would already be cloudy before anything rises."""
    heights_m = make_atmospheres.compute_layer_heights(domain)
    if not heights_m[0] < conditions.mixed_depth_m:
        raise ValueError(
            f"the cells are too tall for a mixed layer of {conditions.mixed_depth_m} m; the middle of the lowest one is"
            f" at {heights_m[0]} m. Use more cells along z.",
        )
    theta_k = _compute_theta(
        conditions=conditions,
        heights_m=heights_m,
    )
    ## vapour changes the pressure by so little that dry air is close enough for the humidity
    dry_atmosphere = make_atmospheres.balance_atmosphere(
        theta_k=theta_k,
        total_water_kg_per_kg=numpy.zeros_like(theta_k),
        surface_pressure_pa=conditions.surface_pressure_pa,
        domain=domain,
    )
    saturation_water_kg_per_kg = numpy.array(
        [
            condense_water.compute_saturation_water(_temperature_k, _pressure_pa)
            for _temperature_k, _pressure_pa in zip(
                theta_k * dry_atmosphere.exner,
                dry_atmosphere.pressure_pa,
                strict=True,
            )
        ],
    )
    total_water_kg_per_kg = numpy.where(
        heights_m < conditions.mixed_depth_m,
        conditions.surface_water_kg_per_kg,
        numpy.minimum(conditions.humidity * saturation_water_kg_per_kg, conditions.surface_water_kg_per_kg),
    )
    is_cloudy = bool(numpy.any(total_water_kg_per_kg >= saturation_water_kg_per_kg))
    if is_cloudy:
        raise ValueError(
            "the mixed layer is already cloudy at the top; lower `surface_water_kg_per_kg` or `mixed_depth_m`,"
            " or raise `surface_theta_k`.",
        )
    return make_atmospheres.balance_atmosphere(
        theta_k=theta_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        surface_pressure_pa=conditions.surface_pressure_pa,
        domain=domain,
    )


def _compute_mean_wind(
    *,
    conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    return conditions.wind_shear_per_s * (heights_m - numpy.mean(heights_m))


def make_drive(
    conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
) -> Drive:
    """Collect what keeps clouds coming, for `move_air.advance_until`."""
    return Drive(
        ground_heating_w_per_m2=conditions.ground_heating_w_per_m2,
        ground_evaporation_w_per_m2=conditions.ground_evaporation_w_per_m2,
        recovery_time_seconds=conditions.recovery_time_seconds,
        mean_wind_m_per_s=_compute_mean_wind(
            conditions=conditions,
            heights_m=atmosphere.heights_m,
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
    wind_m_per_s = _compute_mean_wind(
        conditions=conditions,
        heights_m=atmosphere.heights_m,
    )
    return AirState(
        velocity_m_per_s=remove_divergence.remove_divergence(
            Velocity(
                x_faces=state.velocity_m_per_s.x_faces + wind_m_per_s,
                y_faces=state.velocity_m_per_s.y_faces,
                z_faces=state.velocity_m_per_s.z_faces,
            ),
            cell_widths_m=atmosphere.domain.cell_widths_m,
        ),
        liquid_theta_k=state.liquid_theta_k,
        total_water_kg_per_kg=state.total_water_kg_per_kg,
        time_seconds=state.time_seconds,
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
    theta_changes_k = numpy.where(
        atmosphere.heights_m < conditions.mixed_depth_m,
        THETA_UNEVENNESS_K * random_generator.normal(size=num_cells),
        0.0,
    )
    wind_m_per_s = _compute_mean_wind(
        conditions=conditions,
        heights_m=atmosphere.heights_m,
    )
    return AirState(
        velocity_m_per_s=Velocity(
            x_faces=numpy.broadcast_to(wind_m_per_s, num_cells).copy(),
            y_faces=numpy.zeros(num_cells),
            z_faces=numpy.zeros((num_cells[0], num_cells[1], num_cells[2] + 1)),
        ),
        liquid_theta_k=atmosphere.theta_k + theta_changes_k,
        total_water_kg_per_kg=numpy.broadcast_to(atmosphere.total_water_kg_per_kg, num_cells).copy(),
        time_seconds=0.0,
    ).convert_to(AIR_NUMBER_TYPE)


## } MODULE
