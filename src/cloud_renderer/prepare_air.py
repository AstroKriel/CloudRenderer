## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

## third-party
import numpy

from scipy import ndimage as scipy_ndimage

## personal
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import (
    condense_water,
    generate_atmospheres,
    generate_bubbles,
    remove_divergence,
)
from cloud_renderer.air_types import FlowFields, Velocity
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.condition_types import CirrusLayer, CloudConditions
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere

##
## === GLOBAL PARAMS
##

POTENTIAL_TEMPERATURE_PERTURBATION_K: float = 0.1
## the stratosphere is very dry, because water freezes out of the air on its way there
STRATOSPHERE_RELATIVE_HUMIDITY: float = 0.05
## how wide the damper and warmer patches in the cirrus layer are: the standard deviation of their blurring, in m
CIRRUS_PATCH_WIDTH_M: float = 300.0
CIRRUS_POTENTIAL_TEMPERATURE_PERTURBATION_K: float = 0.15
## the cirrus layer fades in and out over this distance
CIRRUS_EDGE_M: float = 300.0
SHEAR_ROOM_M: float = 2600.0
## 32-bit numbers have about seven digits; what they round off is tiny next to what a grid of 100 m cells leaves out,
## and the computer gets through twice as many at a time
AIR_NUMBER_TYPE: type[numpy.float32] | type[numpy.float64] = numpy.float32

##
## === CONDITIONS TO STILL AIR
##


def _compute_stratosphere_potential_temperature(
    *,
    cloud_conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    """Compute the potential temperature of air that is as cold as it is at the tropopause."""
    mixed_potential_temperature_k = cloud_conditions.surface_potential_temperature_k
    potential_temperature_gradient_k_per_m = cloud_conditions.potential_temperature_gradient_k_per_m
    base_potential_temperature_k = mixed_potential_temperature_k + potential_temperature_gradient_k_per_m * (
        cloud_conditions.tropopause_height_m - cloud_conditions.mixed_layer_depth_m
    )
    ## the weight of the air lowers `temperature_ratio` by this much from the ground up, times the integral of 1 / potential temperature
    weight_k_per_m = generate_atmospheres.GRAVITY_M_PER_S2 / generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K
    surface_temperature_ratio = (
        cloud_conditions.surface_pressure_pa / generate_atmospheres.REFERENCE_PRESSURE_PA
    )**(generate_atmospheres.GAS_CONSTANT_J_PER_KG_K / generate_atmospheres.HEAT_CAPACITY_J_PER_KG_K)
    inverse_potential_temperature_integral = (
        cloud_conditions.mixed_layer_depth_m / mixed_potential_temperature_k +
        math.log(base_potential_temperature_k / mixed_potential_temperature_k) /
        potential_temperature_gradient_k_per_m
    )
    base_temperature_k = base_potential_temperature_k * (
        surface_temperature_ratio - weight_k_per_m * inverse_potential_temperature_integral
    )
    return base_potential_temperature_k * numpy.exp(
        weight_k_per_m * (heights_m - cloud_conditions.tropopause_height_m) / base_temperature_k,
    )


def _compute_potential_temperature(
    *,
    cloud_conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    heights_above_mixed = numpy.maximum(heights_m - cloud_conditions.mixed_layer_depth_m, 0.0)
    potential_temperature_k = (
        cloud_conditions.surface_potential_temperature_k +
        cloud_conditions.potential_temperature_gradient_k_per_m * heights_above_mixed
    )
    cirrus_layer = cloud_conditions.cirrus_layer
    if cirrus_layer is not None:
        ## more stable air just above makes up for the layer itself, so that it leaves no trace further up
        depth_m = cirrus_layer.top_height_m - cirrus_layer.bottom_height_m
        missing_potential_temperature_k = (
            cloud_conditions.potential_temperature_gradient_k_per_m -
            cirrus_layer.potential_temperature_gradient_k_per_m
        ) * depth_m
        potential_temperature_k -= numpy.interp(
            heights_m,
            (
                cirrus_layer.bottom_height_m,
                cirrus_layer.top_height_m,
                cirrus_layer.top_height_m + CIRRUS_EDGE_M,
            ),
            (0.0, missing_potential_temperature_k, 0.0),
        )
    is_high = heights_m > cloud_conditions.tropopause_height_m
    has_stratosphere = bool(numpy.any(is_high))
    if has_stratosphere:
        potential_temperature_k[is_high] = _compute_stratosphere_potential_temperature(
            cloud_conditions=cloud_conditions,
            heights_m=heights_m[is_high],
        )
    return potential_temperature_k


def _compute_cirrus_weights(
    *,
    cirrus_layer: CirrusLayer,
    heights_m: FloatArray,
) -> FloatArray:
    """Compute how much each layer of cells belongs to the cirrus layer, from 0 to 1."""
    return numpy.clip(
        numpy.minimum(
            heights_m - cirrus_layer.bottom_height_m + CIRRUS_EDGE_M,
            cirrus_layer.top_height_m - heights_m,
        ) / CIRRUS_EDGE_M,
        0.0,
        1.0,
    )


def _compute_relative_humidities(
    *,
    cloud_conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    relative_humidities = numpy.where(
        heights_m < cloud_conditions.tropopause_height_m,
        cloud_conditions.relative_humidity,
        STRATOSPHERE_RELATIVE_HUMIDITY,
    )
    if cloud_conditions.cirrus_layer is None:
        return relative_humidities
    else:
        cirrus_weights = _compute_cirrus_weights(
            cirrus_layer=cloud_conditions.cirrus_layer,
            heights_m=heights_m,
        )
        return relative_humidities + cirrus_weights * (
            cloud_conditions.cirrus_layer.relative_humidity - relative_humidities
        )


def generate_atmosphere(
    cloud_conditions: CloudConditions,
    *,
    domain: Domain,
) -> Atmosphere:
    """Work out the still air for some conditions; raise if the air would already be cloudy before anything rises."""
    heights_m = generate_atmospheres.compute_layer_heights(domain)
    if not heights_m[0] < cloud_conditions.mixed_layer_depth_m:
        raise ValueError(
            f"the cells are too tall for a mixed layer of {cloud_conditions.mixed_layer_depth_m} m; the middle of the lowest one is"
            f" at {heights_m[0]} m. Use more cells along z.",
        )
    potential_temperature_k = _compute_potential_temperature(
        cloud_conditions=cloud_conditions,
        heights_m=heights_m,
    )
    ## vapour changes the pressure by so little that dry air is close enough for the humidity
    dry_atmosphere = generate_atmospheres.compute_hydrostatic_atmosphere(
        potential_temperature_k=potential_temperature_k,
        total_water_kg_per_kg=numpy.zeros_like(potential_temperature_k),
        surface_pressure_pa=cloud_conditions.surface_pressure_pa,
        domain=domain,
    )
    saturation_water_kg_per_kg = condense_water.compute_saturation_profile(
        temperatures_k=potential_temperature_k * dry_atmosphere.temperature_ratio,
        pressures_pa=dry_atmosphere.pressure_pa,
    )
    relative_humidities = _compute_relative_humidities(
        cloud_conditions=cloud_conditions,
        heights_m=heights_m,
    )
    total_water_kg_per_kg = numpy.where(
        heights_m < cloud_conditions.mixed_layer_depth_m,
        cloud_conditions.surface_water_kg_per_kg,
        numpy.minimum(
            relative_humidities * saturation_water_kg_per_kg,
            cloud_conditions.surface_water_kg_per_kg,
        ),
    )
    ## the cirrus layer is allowed to be
    is_mixed = heights_m < cloud_conditions.mixed_layer_depth_m
    is_cloudy = bool(numpy.any(is_mixed & (total_water_kg_per_kg >= saturation_water_kg_per_kg)))
    if is_cloudy:
        raise ValueError(
            "the mixed layer is already cloudy at the top; lower `surface_water_kg_per_kg` or `mixed_layer_depth_m`,"
            " or raise `surface_potential_temperature_k`.",
        )
    return generate_atmospheres.compute_hydrostatic_atmosphere(
        potential_temperature_k=potential_temperature_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        surface_pressure_pa=cloud_conditions.surface_pressure_pa,
        domain=domain,
    )


##
## === CONDITIONS TO WIND AND FORCING
##


def _compute_average_wind(
    *,
    cloud_conditions: CloudConditions,
    heights_m: FloatArray,
) -> FloatArray:
    wind_m_per_s = cloud_conditions.wind_shear_per_s * (heights_m - numpy.mean(heights_m))
    cirrus_layer = cloud_conditions.cirrus_layer
    if cirrus_layer is None:
        return wind_m_per_s
    else:
        ## keep the wind lower down as it is, so that the clouds there stay above the same landscape
        shear_bottom_m = cirrus_layer.bottom_height_m - SHEAR_ROOM_M
        return wind_m_per_s + cirrus_layer.wind_shear_per_s * (
            numpy.clip(heights_m, shear_bottom_m, cirrus_layer.top_height_m) - shear_bottom_m
        )


def create_forcing(
    cloud_conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
) -> Forcing:
    """Collect what heats, moistens, and relaxes the air, for `move_air.advance_until`."""
    return Forcing(
        ground_heating_w_per_m2=cloud_conditions.ground_heating_w_per_m2,
        ground_evaporation_w_per_m2=cloud_conditions.ground_evaporation_w_per_m2,
        relaxation_time_s=cloud_conditions.relaxation_time_s,
        average_wind_m_per_s=_compute_average_wind(
            cloud_conditions=cloud_conditions,
            heights_m=atmosphere.heights_m,
        ),
    )


##
## === CONDITIONS TO MOVING AIR
##


def generate_bubble_in_wind(
    cloud_conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> FlowFields:
    """Set the wind blowing, and put the warm bubble in the mixed layer."""
    flow_fields = generate_bubbles.generate_bubble_in_still_air(
        cloud_conditions.bubble,
        atmosphere=atmosphere,
        seed=seed,
    )
    wind_m_per_s = _compute_average_wind(
        cloud_conditions=cloud_conditions,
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
            density_profile=generate_atmospheres.compute_density_profile(atmosphere.densities_kg_per_m3),
        ),
        liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
        total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
        sim_time_s=flow_fields.sim_time_s,
    ).convert_to(AIR_NUMBER_TYPE)


def _generate_patches(
    *,
    domain: Domain,
    random_generator: numpy.random.Generator,
) -> FloatArray:
    """Generate smooth random patches across the region, around 0, with a standard deviation of 1 if there is room for them."""
    patches = numpy.asarray(
        scipy_ndimage.gaussian_filter(
            random_generator.normal(size=domain.num_cells[:2]),
            sigma=[CIRRUS_PATCH_WIDTH_M / _cell_width_m for _cell_width_m in domain.cell_widths_m[:2]],
            mode="wrap",
        ),
        dtype=numpy.float64,
    )
    spread = float(numpy.std(patches))
    if spread > 0.0:
        return patches / spread
    else:
        return patches


def generate_perturbed_air(
    cloud_conditions: CloudConditions,
    *,
    atmosphere: Atmosphere,
    seed: int = 0,
) -> FlowFields:
    """
    Set the wind blowing, with no bubble; the mixed layer only has small perturbations from cell to cell.

    Air that is heated from the ground needs some perturbations to grow from. Perfectly even air would warm evenly, and never rise. The cirrus layer starts with damper and drier patches, some of which are cloudy.
    """
    num_cells = atmosphere.domain.num_cells
    random_generator = numpy.random.default_rng(seed)
    potential_temperature_changes_k = numpy.where(
        atmosphere.heights_m < cloud_conditions.mixed_layer_depth_m,
        POTENTIAL_TEMPERATURE_PERTURBATION_K * random_generator.normal(size=num_cells),
        0.0,
    )
    total_water_kg_per_kg = numpy.broadcast_to(atmosphere.total_water_kg_per_kg, num_cells).copy()
    if cloud_conditions.cirrus_layer is not None:
        patches = _generate_patches(
            domain=atmosphere.domain,
            random_generator=random_generator,
        )[:, :, numpy.newaxis] * _compute_cirrus_weights(
            cirrus_layer=cloud_conditions.cirrus_layer,
            heights_m=atmosphere.heights_m,
        )
        potential_temperature_changes_k += CIRRUS_POTENTIAL_TEMPERATURE_PERTURBATION_K * patches
        total_water_kg_per_kg *= numpy.maximum(
            1.0 + cloud_conditions.cirrus_layer.humidity_perturbation_fraction * patches,
            0.0,
        )
    wind_m_per_s = _compute_average_wind(
        cloud_conditions=cloud_conditions,
        heights_m=atmosphere.heights_m,
    )
    return FlowFields(
        velocity_m_per_s=Velocity(
            x_faces=numpy.broadcast_to(wind_m_per_s, num_cells).copy(),
            y_faces=numpy.zeros(num_cells),
            z_faces=numpy.zeros((num_cells[0], num_cells[1], num_cells[2] + 1)),
        ),
        liquid_potential_temperature_k=atmosphere.potential_temperature_k + potential_temperature_changes_k,
        total_water_kg_per_kg=total_water_kg_per_kg,
        sim_time_s=0.0,
    ).convert_to(AIR_NUMBER_TYPE)


## } MODULE
