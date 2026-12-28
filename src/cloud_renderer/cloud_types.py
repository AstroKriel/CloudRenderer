## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math
from dataclasses import dataclass
from typing import TypeAlias

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box, FloatArray

##
## === TYPE ALIASES
##

Vector: TypeAlias = tuple[float, float, float]

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Cloud:
    """
    How strongly each cell of a grid scatters light; lengths are in metres, and z points up.

    Fields
    ---
    - `extinctions`:
        Shape (num_cells_x, num_cells_y, num_cells_z); finite and not negative, in 1/m. One over it is how far light gets, on average, before a droplet scatters it.

    - `box`:
        The outer edges of the grid.
    """

    extinctions: FloatArray
    box: Box

    def __post_init__(
        self,
    ) -> None:
        if self.extinctions.ndim != 3 or min(self.extinctions.shape) < 2:
            raise ValueError(
                f"`extinctions` must be 3D with at least 2 cells along each axis; got shape {self.extinctions.shape}.",
            )
        extinctions_are_valid = bool(numpy.all(numpy.isfinite(self.extinctions) & (self.extinctions >= 0.0)))
        if not extinctions_are_valid:
            raise ValueError("`extinctions` must be finite and not negative.")

    @property
    def cell_widths(
        self,
    ) -> Vector:
        num_cells_x, num_cells_y, num_cells_z = self.extinctions.shape
        return (
            (self.box.upper_corner[0] - self.box.lower_corner[0]) / num_cells_x,
            (self.box.upper_corner[1] - self.box.lower_corner[1]) / num_cells_y,
            (self.box.upper_corner[2] - self.box.lower_corner[2]) / num_cells_z,
        )


@dataclass(frozen=True)
class Lighting:
    """
    What lights the scene: a distant light source such as the sun, the sky, and the ground. Colours are red, green, and blue, and may be brighter than 1.

    Fields
    ---
    - `light_azimuth`, `light_elevation`:
        Where the light source is, in radians. Azimuth is measured anticlockwise from +x, seen from above.

    - `light_color`:
        The power that arrives from the light source, per area facing it.

    - `zenith_color`, `horizon_color`:
        How bright the sky looks. Near the horizon it is almost white, but blue enough for a white cloud to stand out.

    - `ground_color`:
        The light that comes up from the ground onto the clouds. The ground itself is hidden by haze.
    """

    light_azimuth: float = -2.6
    light_elevation: float = 0.6
    light_color: Vector = (5.0, 4.7, 4.2)
    zenith_color: Vector = (0.03, 0.12, 0.42)
    horizon_color: Vector = (0.60, 0.75, 0.95)
    ground_color: Vector = (0.06, 0.09, 0.12)

    @property
    def light_direction(
        self,
    ) -> Vector:
        """The unit vector towards the light source."""
        return (
            math.cos(self.light_elevation) * math.cos(self.light_azimuth),
            math.cos(self.light_elevation) * math.sin(self.light_azimuth),
            math.sin(self.light_elevation),
        )


## } MODULE
