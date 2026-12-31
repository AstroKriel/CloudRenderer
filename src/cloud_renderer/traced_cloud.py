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
    sample_directions,
    shine_light,
)
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.prepare_grids import CloudGrids
from cloud_renderer.shine_light import LightParams

##
## === DATA TYPES
##


@dataclass(frozen=True)
class TracedCloudScene:
    """
    A cloud where light scatters as often as it does in a real one; each picture is noisy.

    One random path is followed for each ray, so the average of many pictures is the answer. Droplets absorb nothing, which is nearly true of water in visible light.

    Fields
    ---
    - `max_scatterings`:
        Light that has scattered more often than this is dropped, which darkens the picture slightly.

    - `random_generator`:
        Moves on with every picture, so that no two have the same noise.
    """

    cloud: Cloud
    lighting: Lighting = field(default_factory=Lighting)
    asymmetry: float = 0.85
    max_scatterings: int = 1000
    random_generator: numpy.random.Generator = field(default_factory=lambda: numpy.random.default_rng(0))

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
            param=self.max_scatterings,
            param_name="max_scatterings",
            require_positive=True,
            allow_zero=True,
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

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the light found by one random path for each ray; shape (num_rays, 3)."""
        enter_distances_m, exit_distances_m = compute_intersections.compute_box_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            box=self.cloud.box,
        )
        return _trace_rays(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            enter_distances_m=enter_distances_m,
            exit_distances_m=exit_distances_m,
            ray_seeds=self.random_generator.integers(
                low=0,
                high=2**32,
                size=ray_directions.shape[0],
            ),
            cloud_grids=self.cloud_grids,
            light_optical_depths=self.light_optical_depths,
            light_params=shine_light.create_light_params(self.lighting),
            asymmetry=self.asymmetry,
            max_extinction_per_m=float(numpy.max(self.cloud.extinctions_per_m)),
            max_scatterings=self.max_scatterings,
        )


##
## === COMPILED LOOPS
##


@numba.njit(error_model="numpy")
def _find_scattering(
    point: Vector,
    direction: Vector,
    cloud_grids: CloudGrids,
    max_extinction_per_m: float,
) -> tuple[Vector, bool]:
    """
    Follow light to the droplet that scatters it next; return the point, and whether there was one.

    Pretend that the cloud is as thick everywhere as at its thickest, so that a random distance to the next droplet is easy to pick. Then let the droplet be real with a chance of the true extinction over the pretend one, and otherwise carry on. This gives exactly the right distances, without steps. It is called Woodcock tracking, after Woodcock et al. (1965), Argonne National Laboratory report ANL-7050, 557.
    """
    while True:
        clear_distance = prepare_grids.get_clear_distance(point, cloud_grids)
        if clear_distance < 0.0:
            return point, False
        if clear_distance > 0.0:
            point = vector_operators.add_scaled_vector(point, direction, clear_distance)
            continue
        random_distance = -numpy.log(1.0 - numpy.random.random()) / max_extinction_per_m
        point = vector_operators.add_scaled_vector(point, direction, random_distance)
        is_outside = prepare_grids.get_clear_distance(point, cloud_grids) < 0.0
        if is_outside:
            return point, False
        extinction = prepare_grids.interpolate_at_point(cloud_grids.extinctions_per_m, point, cloud_grids)
        is_real_collision = numpy.random.random() * max_extinction_per_m < extinction
        if is_real_collision:
            return point, True


@numba.njit(error_model="numpy")
def _trace_path(
    point: Vector,
    direction: Vector,
    cloud_grids: CloudGrids,
    light_optical_depths: NDArray[numpy.float64],
    light_params: LightParams,
    asymmetry: float,
    max_extinction_per_m: float,
    max_scatterings: int,
) -> Vector:
    """
    Follow one random path backwards from the viewer, and return the light that it finds.

    Light runs the same way in both directions, so starting at the viewer wastes no paths. At each droplet, the path collects the light that gets there directly from the source. When it leaves the cloud, it collects the sky or the ground.
    """
    collected_light = 0.0
    background_color = (0.0, 0.0, 0.0)
    for scattering_index in range(max_scatterings + 1):
        point, is_scattered = _find_scattering(point, direction, cloud_grids, max_extinction_per_m)
        if not is_scattered:
            ## a path that never met a droplet is looking straight past the cloud
            if scattering_index == 0:
                background_color = shine_light.compute_background_color(direction, light_params)
            else:
                background_color = shine_light.compute_surrounding_color(direction, light_params)
            break
        if scattering_index == max_scatterings:
            break
        cos_light_angle = (
            direction[0] * light_params.light_x + direction[1] * light_params.light_y +
            direction[2] * light_params.light_z
        )
        light_optical_depth = prepare_grids.interpolate_at_point(light_optical_depths, point, cloud_grids)
        collected_light += numpy.exp(-light_optical_depth) * compute_phase_functions.compute_phase_function(
            cos_light_angle,
            asymmetry,
        )
        direction = sample_directions.sample_scattered_direction(direction, asymmetry)
    light_row = shine_light.LIGHT_ROW
    return (
        background_color[0] + collected_light * light_params.colors[light_row, 0],
        background_color[1] + collected_light * light_params.colors[light_row, 1],
        background_color[2] + collected_light * light_params.colors[light_row, 2],
    )


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _trace_rays(
    ray_origin: NDArray[numpy.float64],
    ray_directions: NDArray[numpy.float64],
    enter_distances_m: NDArray[numpy.float64],
    exit_distances_m: NDArray[numpy.float64],
    ray_seeds: NDArray[numpy.int64],
    cloud_grids: CloudGrids,
    light_optical_depths: NDArray[numpy.float64],
    light_params: LightParams,
    asymmetry: float,
    max_extinction_per_m: float,
    max_scatterings: int,
) -> NDArray[numpy.float64]:
    """Follow one path for each ray."""
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.zeros((num_rays, 3))
    for ray_index in numba.prange(num_rays):
        origin = (ray_origin[0], ray_origin[1], ray_origin[2])
        direction = (
            ray_directions[ray_index, 0],
            ray_directions[ray_index, 1],
            ray_directions[ray_index, 2],
        )
        path_length = exit_distances_m[ray_index] - enter_distances_m[ray_index]
        if path_length > 0.0:
            ## a seed for each ray gives the same picture whichever core draws it
            numpy.random.seed(ray_seeds[ray_index])
            ## start just inside, where rounding cannot put the point outside
            start_distance = enter_distances_m[ray_index] + 1e-9 * (path_length + exit_distances_m[ray_index])
            ray_color = _trace_path(
                vector_operators.add_scaled_vector(origin, direction, start_distance),
                direction,
                cloud_grids,
                light_optical_depths,
                light_params,
                asymmetry,
                max_extinction_per_m,
                max_scatterings,
            )
        else:
            ray_color = shine_light.compute_background_color(direction, light_params)
        ray_colors[ray_index, 0] = ray_color[0]
        ray_colors[ray_index, 1] = ray_color[1]
        ray_colors[ray_index, 2] = ray_color[2]
    return ray_colors


## } MODULE
