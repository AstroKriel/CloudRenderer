## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass, field

## third-party
import numpy

## personal
from heimdall import validate_types
from hlidskjalf.scene_types import Box, FloatArray

## local
from cloud_renderer import condense_water
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_atmospheres import Atmosphere
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === GLOBAL PARAMS
##

WATER_DENSITY_KG_PER_M3: float = 1000.0
ICE_DENSITY_KG_PER_M3: float = 917.0
## less than this is haze that cannot be seen, in kg per kg of air
MIN_CLOUD_WATER_KG_PER_KG: float = 1e-6
NUM_QUICK_OCTAVES: int = 8

##
## === DATA TYPES
##


@dataclass(frozen=True)
class CloudAppearance:
    """
    What changes the picture of a cloud but not how it grows, so that trying other values needs no new simulation.

    Fields
    ---
    - `droplet_radius_m`:
        In m. The same water in smaller droplets has more surface, so it scatters more light and looks thicker.

    - `crystal_radius_m`:
        The same for ice, in m. Crystals grow larger than droplets, so clouds of ice look thinner.
    """

    droplet_radius_m: float = 10.0e-6
    crystal_radius_m: float = 30.0e-6
    lighting: Lighting = field(default_factory=Lighting)

    def __post_init__(
        self,
    ) -> None:
        for param_name in (
                "droplet_radius_m",
                "crystal_radius_m",
        ):
            validate_types.ensure_finite_scalar(
                param=getattr(self, param_name),
                param_name=param_name,
                require_positive=True,
                allow_zero=False,
            )


##
## === WATER TO SCENE
##


def compute_side_weights(
    side_distances_m: FloatArray,
    *,
    edge_width_m: float,
) -> FloatArray:
    """Compute how much cells erode: 1 at a distance of 0 from the outermost cell or beyond it, falling smoothly to 0 at `edge_width_m`."""
    return numpy.clip(1.0 - side_distances_m / edge_width_m, 0.0, 1.0)**2


def erode_cloud_sides(
    cloud_water_kg_per_kg: FloatArray,
    *,
    side_weights_x: FloatArray,
    side_weights_y: FloatArray,
    removed_water_kg_per_kg: float,
) -> FloatArray:
    """
    Take away up to `removed_water_kg_per_kg` from each cell; the weights say which part of it, for each cell along x and y.

    Taking away the same amount from every cell at some distance erodes a cloud from its thin edges, as if it were evaporating.
    """
    weights = numpy.maximum(
        side_weights_x[:, numpy.newaxis],
        side_weights_y[numpy.newaxis, :],
    )
    return numpy.maximum(cloud_water_kg_per_kg - removed_water_kg_per_kg * weights[:, :, numpy.newaxis], 0.0)


def round_off_sides(
    cloud_water_kg_per_kg: FloatArray,
    *,
    domain: Domain,
    edge_width_m: float,
) -> FloatArray:
    """
    Take water away near the sides, more of it the closer they are, so that no cloud ends in a flat wall.

    A cloud that drifts out of one side comes back in at the other, so the picture would show it cut in two.
    """
    validate_types.ensure_in_bounds(
        param=edge_width_m,
        param_name="edge_width_m",
        min_value=0.0,
        max_value=0.5 * min(domain.extents_m[:2]),
        include_min=False,
    )
    side_weights = [
        compute_side_weights(
            numpy.minimum(
                numpy.arange(_num_cells),
                numpy.arange(_num_cells)[::-1],
            ) * _cell_width_m,
            edge_width_m=edge_width_m,
        ) for _num_cells, _cell_width_m in zip(domain.num_cells[:2], domain.cell_widths_m[:2], strict=True)
    ]
    return erode_cloud_sides(
        cloud_water_kg_per_kg,
        side_weights_x=side_weights[0],
        side_weights_y=side_weights[1],
        removed_water_kg_per_kg=float(numpy.max(cloud_water_kg_per_kg)),
    )


def generate_cloud(
    cloud_water_kg_per_kg: FloatArray,
    *,
    atmosphere: Atmosphere,
    cloud_appearance: CloudAppearance,
    box: Box | None = None,
) -> Cloud:
    """
    Turn droplets and ice into the strength with which it scatters light. The cells fill `box`; if it is left out, that is the whole domain, centred on x = y = 0.

    A droplet much larger than the wavelength removes twice the light that falls on it: half is hit, and half bends around the edge. Adding that up over all droplets gives `3/2 * water per volume / (density of water * radius)`. Crystals of ice are treated as balls too.
    """
    ice_fractions = numpy.array(
        [
            condense_water.compute_ice_fraction(_temperature_k)
            for _temperature_k in atmosphere.potential_temperature_k * atmosphere.temperature_ratio
        ],
    )
    ## the area that a kg of droplets, and a kg of crystals, puts in the way of light
    areas_m2_per_kg = (1.0 - ice_fractions) / (
        WATER_DENSITY_KG_PER_M3 * cloud_appearance.droplet_radius_m
    ) + ice_fractions / (ICE_DENSITY_KG_PER_M3 * cloud_appearance.crystal_radius_m)
    visible_water_kg_per_kg = numpy.where(
        cloud_water_kg_per_kg > MIN_CLOUD_WATER_KG_PER_KG,
        cloud_water_kg_per_kg,
        0.0,
    )
    if box is None:
        extent_x_m, extent_y_m, extent_z_m = atmosphere.domain.extents_m
        box = Box(
            lower_corner=(-0.5 * extent_x_m, -0.5 * extent_y_m, 0.0),
            upper_corner=(0.5 * extent_x_m, 0.5 * extent_y_m, extent_z_m),
        )
    return Cloud(
        extinctions_per_m=1.5 * visible_water_kg_per_kg * atmosphere.densities_kg_per_m3 * areas_m2_per_kg,
        box=box,
    )


def create_traced_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    atmosphere: Atmosphere,
    cloud_appearance: CloudAppearance,
) -> TracedCloudScene:
    return TracedCloudScene(
        cloud=generate_cloud(
            cloud_water_kg_per_kg,
            atmosphere=atmosphere,
            cloud_appearance=cloud_appearance,
        ),
        lighting=cloud_appearance.lighting,
    )


def create_marched_scene(
    cloud_water_kg_per_kg: FloatArray,
    *,
    atmosphere: Atmosphere,
    cloud_appearance: CloudAppearance,
    box: Box | None = None,
) -> MarchedCloudScene:
    """Create a scene without noise that is quick to draw, for clouds that change while you watch; the light is imitated. For `box`, see `generate_cloud`."""
    return MarchedCloudScene(
        cloud=generate_cloud(
            cloud_water_kg_per_kg,
            atmosphere=atmosphere,
            cloud_appearance=cloud_appearance,
            box=box,
        ),
        lighting=cloud_appearance.lighting,
        num_octaves=NUM_QUICK_OCTAVES,
        has_skylight=True,
    )


## } MODULE
