## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
from collections.abc import Iterable
from dataclasses import dataclass

## third-party
import numpy
from scipy import ndimage as scipy_ndimage

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import (
    condense_water,
    make_atmospheres,
    remove_divergence,
    start_bubbles,
)
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.domain_types import Domain
from cloud_renderer.drive_air import Drive
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.start_bubbles import Bubble

##
## === DATA TYPES
##


@dataclass(frozen=True)
class HighLayer:
    """
    Moist air high up, such as drifts in ahead of a front, where thin clouds of ice can form.

    Fields
    ---
    - `bottom_height_m`, `top_height_m`:
        In m.

    - `humidity`:
        The average relative humidity next to ice, where 1 is just enough for cloud. The air is uneven, so some of it makes cloud below 1 as well.

    - `humidity_unevenness`:
        By which part of itself the water typically differs from place to place at the start.

    - `theta_gradient_k_per_m`:
        How quickly potential temperature rises with height, in K/m. Clouds need a small value to turn over.

    - `wind_shear_per_s`:
        How much faster the wind along x blows for each metre of height, in 1/s, from `SHEAR_ROOM_M` below the layer up to its top. It pulls falling ice into streaks.
    """

    bottom_height_m: float = 9600.0
    top_height_m: float = 10_600.0
    humidity: float = 1.02
    humidity_unevenness: float = 0.08
    theta_gradient_k_per_m: float = 1.0e-3
    wind_shear_per_s: float = 3.0e-3

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "bottom_height_m",
                "top_height_m",
                "theta_gradient_k_per_m",
                "wind_shear_per_s",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
            )
        validate_types.ensure_finite_scalar(
            param=self.humidity_unevenness,
            param_name="humidity_unevenness",
            require_positive=True,
            allow_zero=True,
        )
        validate_types.ensure_in_bounds(
            param=self.humidity,
            param_name="humidity",
            min_value=0.0,
            max_value=1.5,
        )
        if not 0.0 < self.bottom_height_m < self.top_height_m:
            raise ValueError(
                "`bottom_height_m` must be above 0 and below `top_height_m`;"
                f" got {self.bottom_height_m} and {self.top_height_m}.",
            )


@dataclass(frozen=True)
class CloudConditions:
    """
    The physical conditions that a cloud grows in; what kind of cloud appears follows from them.

    From the ground up, the air has a mixed layer, a layer that clouds grow through, and the stratosphere, where it stops getting colder. Nothing else stops a cloud: it rises for as long as it is warmer than the air around it. To change one condition of a type below, use `dataclasses.replace(TOWERS, wind_shear_per_s=0.004)`.

    Fields
    ---
    - `surface_theta_k`, `surface_water_kg_per_kg`:
        Potential temperature in K and vapour in kg per kg of air, both the same throughout the mixed layer. Together they set the height of the cloud base.

    - `mixed_depth_m`:
        How deep the layer that the sun has stirred is, in m.

    - `theta_gradient_k_per_m`:
        How quickly potential temperature rises with height above the mixed layer, in K/m. This is the stability of the air. Condensing warms rising cloud by just under 0.006 K/m, and by less where dry air mixes in. With a much smaller gradient, the cloud stays warmer than its surroundings and shoots up; with a larger one, it soon stops.

    - `humidity`:
        The relative humidity from the mixed layer to the tropopause, from 0 to 1, next to droplets or ice, whichever the cold allows. Dry air evaporates the edges of a cloud as it mixes in.

    - `tropopause_height_m`:
        Where it stops getting colder with height, in m; the stratosphere begins there. On Earth it is 8 to 18 km up, and only the strongest storms reach it.

    - `high_layer`:
        Moist air high up, which makes thin clouds of ice; `None` leaves them out.

    - `wind_shear_per_s`:
        How much faster the wind along x blows for each metre of height, in 1/s. The view moves with the average wind.

    - `surface_pressure_pa`:
        In Pa.

    - `ground_heating_w_per_m2`, `ground_evaporation_w_per_m2`, `recovery_time_s`:
        What keeps clouds coming, once `make_drive` puts it to work, in W/m^2, W/m^2, and s; see `Drive`.

    - `bubble`:
        The warm air that sets off a single cloud.
    """

    surface_theta_k: float = 299.0
    surface_water_kg_per_kg: float = 15.5e-3
    mixed_depth_m: float = 700.0
    theta_gradient_k_per_m: float = 4.5e-3
    humidity: float = 0.8
    tropopause_height_m: float = 11_000.0
    high_layer: HighLayer | None = HighLayer()
    wind_shear_per_s: float = 0.0
    surface_pressure_pa: float = 101_500.0
    ground_heating_w_per_m2: float = 120.0
    ground_evaporation_w_per_m2: float = 350.0
    recovery_time_s: float = 3600.0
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
        for param_name in (
                "surface_theta_k",
                "mixed_depth_m",
                "theta_gradient_k_per_m",
                "tropopause_height_m",
                "surface_pressure_pa",
                "recovery_time_s",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )
        for param_name in (
                "wind_shear_per_s",
                "ground_heating_w_per_m2",
                "ground_evaporation_w_per_m2",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
            )
        validate_types.ensure_in_bounds(
            param=self.surface_water_kg_per_kg,
            param_name="surface_water_kg_per_kg",
            min_value=0.0,
            max_value=1.0,
            include_max=False,
        )
        validate_types.ensure_in_bounds(
            param=self.humidity,
            param_name="humidity",
            min_value=0.0,
            max_value=1.0,
            include_max=False,
        )
        if self.mixed_depth_m >= self.tropopause_height_m:
            raise ValueError(
                "`mixed_depth_m` must be below `tropopause_height_m`;"
                f" got {self.mixed_depth_m} and {self.tropopause_height_m}.",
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

THETA_UNEVENNESS_K: float = 0.1
## the stratosphere is very dry, because water freezes out of the air on its way there
STRATOSPHERE_HUMIDITY: float = 0.05
## how wide the damper and warmer patches in the high layer are: the standard deviation of their blurring, in m
HIGH_PATCH_WIDTH_M: float = 300.0
HIGH_THETA_UNEVENNESS_K: float = 0.15
## the high layer fades in and out over this distance
HIGH_EDGE_M: float = 300.0
SHEAR_ROOM_M: float = 2600.0
## for the estimate of the tallest clouds: how much warmer than the mixed layer they start, and which part of them is
## replaced by the air around them per metre. Few clouds mix as little as this; the clouds of every type stayed below
## the estimate, or below `MIN_CLOUD_ROOM_M` above the mixed layer, in 3 hours
LIFT_THETA_K: float = 0.5
MIXING_PER_M: float = 1.0e-4
LIFT_STEP_M: float = 100.0
MIN_CLOUD_ROOM_M: float = 2000.0
## in a narrower region, the sides visibly hold clouds back: at 1600 m, `HEAPS` only reach two thirds of their height
MIN_WIDTH_M: float = 3000.0
## a careful choice, not a measured limit
MAX_CELL_RATIO: float = 2.0
## 32-bit numbers have about seven digits; what they round off is tiny next to what a grid of 100 m cells leaves out,
## and the computer gets through twice as many at a time
AIR_NUMBER_TYPE: type[numpy.float32] | type[numpy.float64] = numpy.float32


def estimate_cloud_top(
    conditions: CloudConditions,
) -> float:
    """
    Estimate how high the very tallest clouds can rise, in m; most stop far below that.

    Follow one lump of air from the mixed layer upwards, which slowly mixes with the air around it, and find where it is last lighter than its surroundings.
    """
    lift_height_m = 1.5 * conditions.tropopause_height_m
    num_layers = math.ceil(lift_height_m / LIFT_STEP_M)
    atmosphere = make_atmosphere(
        conditions,
        domain=Domain(
            extents_m=(LIFT_STEP_M, LIFT_STEP_M, num_layers * LIFT_STEP_M),
            num_cells=(1, 1, num_layers),
        ),
    )
    mixing_fractions = numpy.where(
        atmosphere.heights_m > conditions.mixed_depth_m,
        MIXING_PER_M * LIFT_STEP_M,
        0.0,
    )
    theta_k = numpy.empty(num_layers)
    total_water_kg_per_kg = numpy.empty(num_layers)
    layer_theta_k = conditions.surface_theta_k + LIFT_THETA_K
    layer_water_kg_per_kg = conditions.surface_water_kg_per_kg
    for index_z, mixing_fraction in enumerate(mixing_fractions):
        layer_theta_k += mixing_fraction * (atmosphere.theta_k[index_z] - layer_theta_k)
        layer_water_kg_per_kg += mixing_fraction * (
            atmosphere.total_water_kg_per_kg[index_z] - layer_water_kg_per_kg
        )
        theta_k[index_z] = layer_theta_k
        total_water_kg_per_kg[index_z] = layer_water_kg_per_kg
    lump_theta_k = theta_k[numpy.newaxis, numpy.newaxis, :]
    lump_water_kg_per_kg = total_water_kg_per_kg[numpy.newaxis, numpy.newaxis, :]
    buoyancy = condense_water.compute_buoyancy(
        liquid_theta_k=lump_theta_k,
        total_water_kg_per_kg=lump_water_kg_per_kg,
        cloud_water_kg_per_kg=condense_water.compute_cloud_water(
            liquid_theta_k=lump_theta_k,
            total_water_kg_per_kg=lump_water_kg_per_kg,
            atmosphere=atmosphere,
        ),
        atmosphere=atmosphere,
    )[0, 0]
    return float(numpy.max(atmosphere.heights_m[buoyancy > 0.0], initial=0.0))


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
    top_height_m = max(
        estimate_cloud_top(conditions),
        conditions.mixed_depth_m + MIN_CLOUD_ROOM_M,
    )
    if domain.extents_m[2] < top_height_m:
        distortions.append(
            f"the region is only {domain.extents_m[2]:.0f} m tall, so the tallest clouds may hit the top; they can rise to"
            f" about {top_height_m:.0f} m.",
        )
    return distortions


def describe_all_distortions(
    all_conditions: Iterable[CloudConditions],
    *,
    domain: Domain,
) -> list[str]:
    """Do the same for weather that changes between several conditions, without repeating a sentence."""
    distortions = [
        _distortion for _conditions in all_conditions for _distortion in describe_distortions(
            _conditions,
            domain=domain,
        )
    ]
    return list(dict.fromkeys(distortions))


def _compute_stratosphere_theta(
    *,
    conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    """Compute the potential temperature of air that is as cold as it is at the tropopause."""
    mixed_theta_k = conditions.surface_theta_k
    theta_gradient_k_per_m = conditions.theta_gradient_k_per_m
    base_theta_k = mixed_theta_k + theta_gradient_k_per_m * (
        conditions.tropopause_height_m - conditions.mixed_depth_m
    )
    ## the weight of the air lowers `exner` by this much from the ground up, times the integral of 1 / theta
    weight_k_per_m = make_atmospheres.GRAVITY_M_PER_S2 / make_atmospheres.HEAT_CAPACITY_J_PER_KG_K
    surface_exner = (conditions.surface_pressure_pa / make_atmospheres.REFERENCE_PRESSURE_PA)**(
        make_atmospheres.GAS_CONSTANT_J_PER_KG_K / make_atmospheres.HEAT_CAPACITY_J_PER_KG_K
    )
    inverse_theta_integral = conditions.mixed_depth_m / mixed_theta_k + math.log(
        base_theta_k / mixed_theta_k,
    ) / theta_gradient_k_per_m
    base_temperature_k = base_theta_k * (surface_exner - weight_k_per_m * inverse_theta_integral)
    return base_theta_k * numpy.exp(
        weight_k_per_m * (heights_m - conditions.tropopause_height_m) / base_temperature_k,
    )


def _compute_theta(
    *,
    conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    heights_above_mixed = numpy.maximum(heights_m - conditions.mixed_depth_m, 0.0)
    theta_k = conditions.surface_theta_k + conditions.theta_gradient_k_per_m * heights_above_mixed
    high_layer = conditions.high_layer
    if high_layer is not None:
        ## more stable air just above makes up for the layer itself, so that it leaves no trace further up
        depth_m = high_layer.top_height_m - high_layer.bottom_height_m
        missing_theta_k = (conditions.theta_gradient_k_per_m - high_layer.theta_gradient_k_per_m) * depth_m
        theta_k -= numpy.interp(
            heights_m,
            (high_layer.bottom_height_m, high_layer.top_height_m, high_layer.top_height_m + HIGH_EDGE_M),
            (0.0, missing_theta_k, 0.0),
        )
    is_high = heights_m > conditions.tropopause_height_m
    has_stratosphere = bool(numpy.any(is_high))
    if has_stratosphere:
        theta_k[is_high] = _compute_stratosphere_theta(
            conditions=conditions,
            heights_m=heights_m[is_high],
        )
    return theta_k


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
    saturation_water_kg_per_kg = condense_water.compute_saturation_profile(
        temperatures_k=theta_k * dry_atmosphere.exner,
        pressures_pa=dry_atmosphere.pressure_pa,
    )
    humidities = _compute_humidities(
        conditions=conditions,
        heights_m=heights_m,
    )
    total_water_kg_per_kg = numpy.where(
        heights_m < conditions.mixed_depth_m,
        conditions.surface_water_kg_per_kg,
        numpy.minimum(humidities * saturation_water_kg_per_kg, conditions.surface_water_kg_per_kg),
    )
    ## the high layer is allowed to be
    is_mixed = heights_m < conditions.mixed_depth_m
    is_cloudy = bool(numpy.any(is_mixed & (total_water_kg_per_kg >= saturation_water_kg_per_kg)))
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


def _compute_high_weights(
    *,
    high_layer: HighLayer,
    heights_m: FloatArray,
) -> FloatArray:
    """Compute how much each layer of cells belongs to the high layer, from 0 to 1."""
    return numpy.clip(
        numpy.minimum(
            heights_m - high_layer.bottom_height_m + HIGH_EDGE_M,
            high_layer.top_height_m - heights_m,
        ) / HIGH_EDGE_M,
        0.0,
        1.0,
    )


def _compute_humidities(
    *,
    conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    humidities = numpy.where(
        heights_m < conditions.tropopause_height_m,
        conditions.humidity,
        STRATOSPHERE_HUMIDITY,
    )
    if conditions.high_layer is None:
        return humidities
    else:
        high_weights = _compute_high_weights(
            high_layer=conditions.high_layer,
            heights_m=heights_m,
        )
        return humidities + high_weights * (conditions.high_layer.humidity - humidities)


def _compute_mean_wind(
    *,
    conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    wind_m_per_s = conditions.wind_shear_per_s * (heights_m - numpy.mean(heights_m))
    high_layer = conditions.high_layer
    if high_layer is None:
        return wind_m_per_s
    else:
        ## keep the wind lower down as it is, so that the clouds there stay above the same land
        shear_bottom_m = high_layer.bottom_height_m - SHEAR_ROOM_M
        return wind_m_per_s + high_layer.wind_shear_per_s * (
            numpy.clip(heights_m, shear_bottom_m, high_layer.top_height_m) - shear_bottom_m
        )


def make_drive(
    conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
) -> Drive:
    """Collect what keeps clouds coming, for `move_air.advance_until`."""
    return Drive(
        ground_heating_w_per_m2=conditions.ground_heating_w_per_m2,
        ground_evaporation_w_per_m2=conditions.ground_evaporation_w_per_m2,
        recovery_time_s=conditions.recovery_time_s,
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
) -> FlowFields:
    """Set the wind blowing, and put the warm bubble in the mixed layer."""
    flow_fields = start_bubbles.start_bubble(
        conditions.bubble,
        atmosphere=atmosphere,
        seed=seed,
    )
    wind_m_per_s = _compute_mean_wind(
        conditions=conditions,
        heights_m=atmosphere.heights_m,
    )
    return FlowFields(
        velocity_m_per_s=remove_divergence.remove_divergence(
            Velocity(
                x_faces=flow_fields.velocity_m_per_s.x_faces + wind_m_per_s,
                y_faces=flow_fields.velocity_m_per_s.y_faces,
                z_faces=flow_fields.velocity_m_per_s.z_faces,
            ),
            cell_widths_m=atmosphere.domain.cell_widths_m,
            density_profile=make_atmospheres.average_densities(atmosphere.densities_kg_per_m3),
        ),
        liquid_theta_k=flow_fields.liquid_theta_k,
        total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
        time_s=flow_fields.time_s,
    ).convert_to(AIR_NUMBER_TYPE)


def _make_patches(
    *,
    domain: Domain,
    random_generator: numpy.random.Generator,
) -> FloatArray:
    """Make smooth random patches across the region, around 0, with a standard deviation of 1 if there is room for them."""
    patches = numpy.asarray(
        scipy_ndimage.gaussian_filter(
            random_generator.normal(size=domain.num_cells[:2]),
            sigma=[HIGH_PATCH_WIDTH_M / _cell_width_m for _cell_width_m in domain.cell_widths_m[:2]],
            mode="wrap",
        ),
        dtype=numpy.float64,
    )
    spread = float(numpy.std(patches))
    if spread > 0.0:
        return patches / spread
    else:
        return patches


def start_uneven_air(
    conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> FlowFields:
    """
    Set the wind blowing, with no bubble; the mixed layer is only slightly uneven from cell to cell.

    Heat from the ground needs some unevenness to grow from. Perfectly even air would warm evenly, and never rise. The high layer starts with damper and drier patches, some of which are cloudy.
    """
    num_cells = atmosphere.domain.num_cells
    random_generator = numpy.random.default_rng(seed)
    theta_changes_k = numpy.where(
        atmosphere.heights_m < conditions.mixed_depth_m,
        THETA_UNEVENNESS_K * random_generator.normal(size=num_cells),
        0.0,
    )
    total_water_kg_per_kg = numpy.broadcast_to(atmosphere.total_water_kg_per_kg, num_cells).copy()
    if conditions.high_layer is not None:
        patches = _make_patches(
            domain=atmosphere.domain,
            random_generator=random_generator,
        )[:, :, numpy.newaxis] * _compute_high_weights(
            high_layer=conditions.high_layer,
            heights_m=atmosphere.heights_m,
        )
        theta_changes_k += HIGH_THETA_UNEVENNESS_K * patches
        total_water_kg_per_kg *= numpy.maximum(1.0 + conditions.high_layer.humidity_unevenness * patches, 0.0)
    wind_m_per_s = _compute_mean_wind(
        conditions=conditions,
        heights_m=atmosphere.heights_m,
    )
    return FlowFields(
        velocity_m_per_s=Velocity(
            x_faces=numpy.broadcast_to(wind_m_per_s, num_cells).copy(),
            y_faces=numpy.zeros(num_cells),
            z_faces=numpy.zeros((num_cells[0], num_cells[1], num_cells[2] + 1)),
        ),
        liquid_theta_k=atmosphere.theta_k + theta_changes_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        time_s=0.0,
    ).convert_to(AIR_NUMBER_TYPE)


## } MODULE
