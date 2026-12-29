## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass, field

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box, FloatArray

## local
from cloud_renderer import make_atmospheres
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.domain_types import Domain
from cloud_renderer.make_atmospheres import Atmosphere
from cloud_renderer.marched_cloud import MarchedCloudScene
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === GLOBAL PARAMS
##

WATER_DENSITY: float = 1000.0  # kg/m^3
## less than this is haze that cannot be seen, in kg per kg of air
MIN_CLOUD_WATER: float = 1e-5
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
    - `droplet_radius`:
        In m. The same water in smaller droplets has more surface, so it scatters more light and looks thicker.
    """

    droplet_radius: float = 10.0e-6
    lighting: Lighting = field(default_factory=Lighting)

    def __post_init__(
        self,
    ) -> None:
        if not self.droplet_radius > 0.0:
            raise ValueError(f"`droplet_radius` must be positive; got {self.droplet_radius}.")


##
## === WATER TO SCENE
##


def round_off_sides(
    cloud_water: FloatArray,
    *,
    domain: Domain,
    edge_width: float,
) -> FloatArray:
    """
    Take water away near the sides, more of it the closer they are, so that no cloud ends in a flat wall.

    A cloud that drifts out of one side comes back in at the other, so the picture would show it cut in two. Taking away the same amount from every cell at some distance wears a cloud down from its thin edges, as if it were evaporating.
    """
    if not 0.0 < edge_width <= 0.5 * min(domain.extents[:2]):
        raise ValueError(
            f"`edge_width` must be above 0 and at most half of the narrowest side; got {edge_width}.",
        )
    ## 1 in the cells at the sides, falling smoothly to 0 at `edge_width` from them
    side_weights = [
        numpy.clip(
            1.0 - (numpy.minimum(
                numpy.arange(_num_cells),
                numpy.arange(_num_cells)[::-1],
            )) * _cell_width / edge_width,
            0.0,
            1.0,
        )**2 for _num_cells, _cell_width in zip(domain.num_cells[:2], domain.cell_widths[:2], strict=True)
    ]
    weights = numpy.maximum(
        side_weights[0][:, numpy.newaxis],
        side_weights[1][numpy.newaxis, :],
    )
    removed_water = float(numpy.max(cloud_water)) * weights[:, :, numpy.newaxis]
    return numpy.maximum(cloud_water - removed_water, 0.0)


def make_cloud(
    cloud_water: FloatArray,
    *,
    atmosphere: Atmosphere,
    droplet_radius: float,
) -> Cloud:
    """
    Turn liquid water into the strength with which it scatters light.

    A droplet much larger than the wavelength removes twice the light that falls on it: half is hit, and half bends around the edge. Adding that up over all droplets gives `3/2 * water per volume / (density of water * radius)`.
    """
    temperatures = atmosphere.theta * atmosphere.exner
    air_densities = atmosphere.pressure / (make_atmospheres.GAS_CONSTANT * temperatures)
    visible_water = numpy.where(cloud_water > MIN_CLOUD_WATER, cloud_water, 0.0)
    extent_x, extent_y, extent_z = atmosphere.domain.extents
    return Cloud(
        extinctions=1.5 * visible_water * air_densities / (WATER_DENSITY * droplet_radius),
        box=Box(
            lower_corner=(-0.5 * extent_x, -0.5 * extent_y, 0.0),
            upper_corner=(0.5 * extent_x, 0.5 * extent_y, extent_z),
        ),
    )


def make_scene(
    cloud_water: FloatArray,
    *,
    atmosphere: Atmosphere,
    appearance: CloudAppearance,
) -> TracedCloudScene:
    return TracedCloudScene(
        cloud=make_cloud(
            cloud_water,
            atmosphere=atmosphere,
            droplet_radius=appearance.droplet_radius,
        ),
        lighting=appearance.lighting,
    )


def make_quick_scene(
    cloud_water: FloatArray,
    *,
    atmosphere: Atmosphere,
    appearance: CloudAppearance,
) -> MarchedCloudScene:
    """Make a scene without noise that is quick to draw, for clouds that change while you watch; the light is imitated."""
    return MarchedCloudScene(
        cloud=make_cloud(
            cloud_water,
            atmosphere=atmosphere,
            droplet_radius=appearance.droplet_radius,
        ),
        lighting=appearance.lighting,
        num_octaves=NUM_QUICK_OCTAVES,
        has_skylight=True,
    )


## } MODULE
