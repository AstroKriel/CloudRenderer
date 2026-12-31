## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass, field
from functools import cached_property

## third-party
import numba
import numpy

from numpy.typing import NDArray

## personal
from heimdall import validate_types
from hlidskjalf import compute_intersections, vector_operators
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import (
    compute_phase_functions,
    prepare_grids,
    shine_light,
)
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.prepare_grids import CloudGrids
from cloud_renderer.shine_light import LightParams

##
## === GLOBAL PARAMS
##

## once less than this fraction of light gets through, nothing behind can be seen
MIN_TRANSMITTANCE: float = 1e-3
## each further octave stands for light that has scattered more often: it is weaker, it has got deeper into
## the cloud, and it has forgotten more of the direction that it came from
OCTAVE_FALLOFF: float = 0.5
## how much weaker each octave is than the one before; chosen so that thick clouds come out about as bright, on
## average, as in `traced_cloud.py`
OCTAVE_STRENGTH: float = 0.7
## the length of a step, as a fraction of a cell; longer steps show up as bands
STEP_FRACTION: float = 0.5

##
## === DATA TYPES
##


@dataclass(frozen=True)
class MarchedCloudScene:
    """
    A cloud lit by a light source, where light reaches the viewer after one scattering; quick enough to drag around.

    With more than one octave, it approximates light that scatters many times by adding weaker and softer copies of the first, as in Wrenninge, Kulla & Lundqvist (2013), ACM SIGGRAPH 2013 Talks, doi:10.1145/2504459.2504518. That looks right, but is not a solution.

    Fields
    ---
    - `asymmetry`:
        The average cosine of the angle that a droplet turns light through.

    - `num_octaves`:
        1 for a single scattering, which is exact up to the size of the cells.

    - `has_skylight`:
        Whether light from the sky and the ground also brightens the cloud. Without it, the shaded side is almost black. It is worked out from how much cloud is straight above and below each point, which is another approximation.
    """

    cloud: Cloud
    lighting: Lighting = field(default_factory=Lighting)
    asymmetry: float = 0.85
    num_octaves: int = 1
    has_skylight: bool = False

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_in_bounds(
            param=self.asymmetry,
            param_name="asymmetry",
            min_value=-1.0,
            max_value=1.0,
            include_min=False,
            include_max=False,
        )
        validate_types.ensure_finite_int(
            param=self.num_octaves,
            param_name="num_octaves",
            require_positive=True,
            allow_zero=False,
        )

    @cached_property
    def cloud_grids(
        self,
    ) -> CloudGrids:
        return prepare_grids.generate_cloud_grids(self.cloud)

    @cached_property
    def light_optical_depths(
        self,
    ) -> FloatArray:
        return prepare_grids.compute_optical_depths(self.lighting.light_direction, self.cloud_grids)

    @cached_property
    def sky_optical_depths(
        self,
    ) -> FloatArray:
        return prepare_grids.compute_optical_depths((0.0, 0.0, 1.0), self.cloud_grids)

    @cached_property
    def ground_optical_depths(
        self,
    ) -> FloatArray:
        return prepare_grids.compute_optical_depths((0.0, 0.0, -1.0), self.cloud_grids)

    @cached_property
    def grid_values(
        self,
    ) -> FloatArray:
        """What `_interpolate_point_values` reads; shape (num_cells_x, num_cells_y, num_cells_z, 4)."""
        return numpy.stack(
            [
                self.cloud_grids.extinctions_per_m,
                self.light_optical_depths,
                self.sky_optical_depths,
                self.ground_optical_depths,
            ],
            axis=-1,
        )

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the light that arrives along each ray, with the sky behind the clouds; shape (num_rays, 3)."""
        return self.draw_in_front(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            background_colors=shine_light.compute_background_colors(
                ray_directions,
                shine_light.create_light_params(self.lighting),
            ),
            background_distances_m=numpy.full(ray_directions.shape[0], numpy.inf),
        )

    def draw_in_front(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
        background_colors: FloatArray,
        background_distances_m: FloatArray,
    ) -> FloatArray:
        """Draw the clouds in front of `background_colors`, which is what each ray sees at `background_distances_m` without them; shape (num_rays, 3)."""
        enter_distances_m, exit_distances_m = compute_intersections.compute_box_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            box=self.cloud.box,
        )
        return _march_rays(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            enter_distances_m=enter_distances_m,
            exit_distances_m=numpy.minimum(exit_distances_m, background_distances_m),
            background_colors=background_colors,
            cloud_grids=self.cloud_grids,
            grid_values=self.grid_values,
            light_params=shine_light.create_light_params(self.lighting),
            asymmetry=self.asymmetry,
            num_octaves=self.num_octaves,
            has_skylight=self.has_skylight,
        )


##
## === COMPILED LOOPS
##


@numba.njit(error_model="numpy")
def _compute_octave_phases(
    cos_light_angle: float,
    asymmetry: float,
    num_octaves: int,
) -> NDArray[numpy.float64]:
    """Compute how much light each octave turns towards the viewer, per steradian; the same all along a ray."""
    octave_phases = numpy.empty(num_octaves)
    octave_factor = 1.0
    octave_weight = 1.0
    for octave_index in range(num_octaves):
        octave_phases[octave_index] = octave_weight * compute_phase_functions.compute_phase_function(
            cos_light_angle,
            octave_factor * asymmetry,
        )
        octave_factor *= OCTAVE_FALLOFF
        octave_weight *= OCTAVE_STRENGTH
    return octave_phases


@numba.njit(error_model="numpy")
def _compute_scattered_fraction(
    light_optical_depth: float,
    octave_phases: NDArray[numpy.float64],
) -> float:
    """Compute the fraction of the light from the source that a point sends along the ray, per steradian."""
    scattered_fraction = 0.0
    octave_factor = 1.0
    for octave_phase in octave_phases:
        scattered_fraction += octave_phase * numpy.exp(-octave_factor * light_optical_depth)
        octave_factor *= OCTAVE_FALLOFF
    return scattered_fraction


@numba.njit(error_model="numpy")
def _count_in_cells(
    point: Vector,
    lower_corner: Vector,
    cells_per_metre: Vector,
) -> Vector:
    """Convert a point from metres to cells, counted from the lower corner of the grid."""
    return (
        (point[0] - lower_corner[0]) * cells_per_metre[0],
        (point[1] - lower_corner[1]) * cells_per_metre[1],
        (point[2] - lower_corner[2]) * cells_per_metre[2],
    )


@numba.njit(
    error_model="numpy",
    inline="always",  # handing a grid to a function costs more than reading it
)
def _get_clear_distance(
    clear_distances_m: NDArray[numpy.float64],
    cell_point: Vector,
) -> float:
    """Get how far a ray can jump, as in `prepare_grids.get_clear_distance`, for a point that is counted in cells."""
    index_x = int(numpy.floor(cell_point[0]))
    index_y = int(numpy.floor(cell_point[1]))
    index_z = int(numpy.floor(cell_point[2]))
    num_cells_x, num_cells_y, num_cells_z = clear_distances_m.shape
    if not (0 <= index_x < num_cells_x and 0 <= index_y < num_cells_y and 0 <= index_z < num_cells_z):
        return -1.0
    return clear_distances_m[index_x, index_y, index_z]


@numba.njit(
    error_model="numpy",
    inline="always",  # handing a grid to a function costs more than reading it
)
def _interpolate_point_values(
    grid_values: NDArray[numpy.float64],
    cell_point: Vector,
) -> tuple[float, float, float, float]:
    """
    Interpolate the extinction, and the depths towards the light source, the sky, and the ground, all at once.

    This gives the same as four calls of `prepare_grids.interpolate_at_point`. The corners and their weights are worked out once instead of four times, and the four values of a cell are next to each other in memory.

    `cell_point` counts in cells from the lower corner of the grid.
    """
    num_cells_x, num_cells_y, num_cells_z, _ = grid_values.shape
    ## count from the centre of the first cell instead; hold the edge value beyond the last centre
    cell_x = min(max(cell_point[0] - 0.5, 0.0), num_cells_x - 1.0)
    cell_y = min(max(cell_point[1] - 0.5, 0.0), num_cells_y - 1.0)
    cell_z = min(max(cell_point[2] - 0.5, 0.0), num_cells_z - 1.0)
    index_x = min(int(cell_x), num_cells_x - 2)
    index_y = min(int(cell_y), num_cells_y - 2)
    index_z = min(int(cell_z), num_cells_z - 2)
    extinction, light_optical_depth, sky_optical_depth, ground_optical_depth = 0.0, 0.0, 0.0, 0.0
    for shift_x in range(2):
        weight_x = abs(1 - shift_x - (cell_x - index_x))
        for shift_y in range(2):
            weight_xy = weight_x * abs(1 - shift_y - (cell_y - index_y))
            for shift_z in range(2):
                weight = weight_xy * abs(1 - shift_z - (cell_z - index_z))
                corner = (index_x + shift_x, index_y + shift_y, index_z + shift_z)
                extinction += weight * grid_values[corner[0], corner[1], corner[2], 0]
                light_optical_depth += weight * grid_values[corner[0], corner[1], corner[2], 1]
                sky_optical_depth += weight * grid_values[corner[0], corner[1], corner[2], 2]
                ground_optical_depth += weight * grid_values[corner[0], corner[1], corner[2], 3]
    return extinction, light_optical_depth, sky_optical_depth, ground_optical_depth


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _march_rays(
    ray_origin: NDArray[numpy.float64],
    ray_directions: NDArray[numpy.float64],
    enter_distances_m: NDArray[numpy.float64],
    exit_distances_m: NDArray[numpy.float64],
    background_colors: NDArray[numpy.float64],
    cloud_grids: CloudGrids,
    grid_values: NDArray[numpy.float64],
    light_params: LightParams,
    asymmetry: float,
    num_octaves: int,
    has_skylight: bool,
) -> NDArray[numpy.float64]:
    """Add up the light that is scattered towards the viewer along each ray, front to back."""
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.zeros((num_rays, 3))
    step_length = STEP_FRACTION * min(
        cloud_grids.cell_width_x_m,
        cloud_grids.cell_width_y_m,
        cloud_grids.cell_width_z_m,
    )
    sky_color = shine_light.compute_average_sky_color(light_params)
    clear_distances_m = cloud_grids.clear_distances_m
    lower_corner = (cloud_grids.lower_x_m, cloud_grids.lower_y_m, cloud_grids.lower_z_m)
    cells_per_metre = (
        1.0 / cloud_grids.cell_width_x_m,
        1.0 / cloud_grids.cell_width_y_m,
        1.0 / cloud_grids.cell_width_z_m,
    )
    for ray_index in numba.prange(num_rays):
        origin = (ray_origin[0], ray_origin[1], ray_origin[2])
        direction = (
            ray_directions[ray_index, 0],
            ray_directions[ray_index, 1],
            ray_directions[ray_index, 2],
        )
        ## light travels from the light source to the point and then to the viewer, against the ray
        cos_light_angle = (
            direction[0] * light_params.light_x + direction[1] * light_params.light_y +
            direction[2] * light_params.light_z
        )
        octave_phases = numpy.empty(0)
        distance = enter_distances_m[ray_index]
        transmittance = 1.0
        scattered_direct_light = 0.0
        scattered_skylight = 0.0
        scattered_groundlight = 0.0
        while distance < exit_distances_m[ray_index] and transmittance > MIN_TRANSMITTANCE:
            clear_distance = _get_clear_distance(
                clear_distances_m,
                _count_in_cells(
                    vector_operators.add_scaled_vector(origin, direction, distance),
                    lower_corner,
                    cells_per_metre,
                ),
            )
            if clear_distance > step_length:
                distance += clear_distance
                continue
            step_size = min(step_length, exit_distances_m[ray_index] - distance)
            extinction, light_optical_depth, sky_optical_depth, ground_optical_depth = _interpolate_point_values(
                grid_values,
                _count_in_cells(
                    vector_operators.add_scaled_vector(origin, direction, distance + 0.5 * step_size),
                    lower_corner,
                    cells_per_metre,
                ),
            )
            distance += step_length
            if extinction == 0.0:
                continue
            ## most rays never meet a cloud, so wait until one does
            if octave_phases.shape[0] == 0:
                octave_phases = _compute_octave_phases(cos_light_angle, asymmetry, num_octaves)
            step_opacity = 1.0 - numpy.exp(-extinction * step_size)
            scattered_direct_light += transmittance * step_opacity * _compute_scattered_fraction(
                light_optical_depth,
                octave_phases,
            )
            if has_skylight:
                ## seen from inside a cloud, half of all directions lead to the sky, and half to the ground
                half_opacity = 0.5 * transmittance * step_opacity
                scattered_skylight += half_opacity * compute_phase_functions.compute_diffuse_fraction(
                    sky_optical_depth,
                    asymmetry,
                )
                scattered_groundlight += half_opacity * compute_phase_functions.compute_diffuse_fraction(
                    ground_optical_depth,
                    asymmetry,
                )
            transmittance *= 1.0 - step_opacity
        for channel_index in range(3):
            ray_colors[ray_index, channel_index] = (
                scattered_direct_light * light_params.colors[shine_light.LIGHT_ROW, channel_index] +
                scattered_skylight * sky_color[channel_index] +
                scattered_groundlight * light_params.colors[shine_light.GROUND_ROW, channel_index] +
                transmittance * background_colors[ray_index, channel_index]
            )
    return ray_colors


## } MODULE
