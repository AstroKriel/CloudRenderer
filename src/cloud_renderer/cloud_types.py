## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass

## personal
from heimdall import validate_arrays, validate_types
from hlidskjalf.scene_types import Box, FloatArray
from hlidskjalf.vector_operators import Vector

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Cloud:
    """
    How strongly each cell of a grid scatters light; lengths are in metres, and z points up.

    Fields
    ---
    - `extinctions_per_m`:
        Shape (num_cells_x, num_cells_y, num_cells_z); finite and not negative, in 1/m. One over it is how far light gets, on average, before a droplet scatters it.

    - `box`:
        The outer edges of the grid.
    """

    extinctions_per_m: FloatArray
    box: Box

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_dims(
            array=self.extinctions_per_m,
            num_dims=3,
            param_name="extinctions_per_m",
        )
        has_enough_cells = min(self.extinctions_per_m.shape) >= 2
        if not has_enough_cells:
            raise ValueError(
                f"`extinctions_per_m` must have at least 2 cells along each axis; got shape {self.extinctions_per_m.shape}.",
            )
        validate_arrays.ensure_finite_array(
            array=self.extinctions_per_m,
            param_name="extinctions_per_m",
        )
        validate_arrays.ensure_nonnegative_array(
            array=self.extinctions_per_m,
            param_name="extinctions_per_m",
        )

    @property
    def cell_widths_m(
        self,
    ) -> Vector:
        num_cells_x, num_cells_y, num_cells_z = self.extinctions_per_m.shape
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
    - `light_azimuth_rad`, `light_elevation_rad`:
        Where the light source is, in radians. Azimuth is measured anticlockwise from +x, seen from above.

    - `light_color`:
        The power that arrives from the light source, per area facing it.

    - `zenith_color`, `horizon_color`:
        How bright the sky looks. Near the horizon it is almost white, but blue enough for a white cloud to stand out.

    - `ground_color`:
        The light that comes up from the ground onto the clouds. The ground itself is hidden by haze.
    """

    light_azimuth_rad: float = -2.6
    light_elevation_rad: float = 0.6
    light_color: Vector = (5.0, 4.7, 4.2)
    zenith_color: Vector = (0.03, 0.12, 0.42)
    horizon_color: Vector = (0.60, 0.75, 0.95)
    ground_color: Vector = (0.06, 0.09, 0.12)

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_scalar(
            param=self.light_azimuth_rad,
            param_name="light_azimuth_rad",
        )
        validate_types.ensure_in_bounds(
            param=self.light_elevation_rad,
            param_name="light_elevation_rad",
            min_value=-0.5 * math.pi,
            max_value=0.5 * math.pi,
        )
        for param_name in (
                "light_color",
                "zenith_color",
                "horizon_color",
                "ground_color",
        ):
            color = getattr(self, param_name)
            validate_types.ensure_tuple_of_numbers(
                param=color,
                param_name=param_name,
                seq_length=3,
            )
            for channel_index, brightness in enumerate(color):
                validate_types.ensure_finite_scalar(
                    param=brightness,
                    param_name=f"{param_name}[{channel_index}]",
                    require_positive=True,
                    allow_zero=True,
                )

    @property
    def light_direction(
        self,
    ) -> Vector:
        """The unit vector towards the light source."""
        return (
            math.cos(self.light_elevation_rad) * math.cos(self.light_azimuth_rad),
            math.cos(self.light_elevation_rad) * math.sin(self.light_azimuth_rad),
            math.sin(self.light_elevation_rad),
        )


## } MODULE
