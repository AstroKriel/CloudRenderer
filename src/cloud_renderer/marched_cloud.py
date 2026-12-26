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
from hlidskjalf import compute_intersections
from hlidskjalf.scene_types import FloatArray
from numpy.typing import NDArray

## local
from cloud_renderer import compute_phases, prepare_grids, shine_light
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
## === COMPILED LOOPS
##


@numba.njit(error_model="numpy")
def _compute_scattered_fraction(
    light_depth: float,
    cos_light_angle: float,
    asymmetry: float,
    num_octaves: int,
) -> float:
    """Compute the fraction of the light from the source that a point sends along the ray, per steradian."""
    scattered_fraction = 0.0
    octave_factor = 1.0
    octave_weight = 1.0
    for _ in range(num_octaves):
        scattered_fraction += (
            octave_weight * numpy.exp(-octave_factor * light_depth) *
            compute_phases.compute_phase(cos_light_angle, octave_factor * asymmetry)
        )
        octave_factor *= OCTAVE_FALLOFF
        octave_weight *= OCTAVE_STRENGTH
    return scattered_fraction


@numba.njit(error_model="numpy")
def _compute_diffuse_fraction(
    optical_depth: float,
    asymmetry: float,
) -> float:
    """
    Compute the fraction of light that gets through a layer of cloud when it may scatter any number of times.

    It falls far more slowly than the light that gets through untouched. Most scatterings barely turn the light, and nothing absorbs it, so it seeps through (the two-stream approximation).
    """
    return 1.0 / (1.0 + 0.75 * (1.0 - asymmetry) * optical_depth)


@numba.njit(
    parallel=True,
    error_model="numpy",
)
def _march_rays(
    ray_origin: NDArray[numpy.float64],
    ray_directions: NDArray[numpy.float64],
    enter_distances: NDArray[numpy.float64],
    exit_distances: NDArray[numpy.float64],
    grids: CloudGrids,
    light_depths: NDArray[numpy.float64],
    sky_depths: NDArray[numpy.float64],
    ground_depths: NDArray[numpy.float64],
    light_params: LightParams,
    asymmetry: float,
    num_octaves: int,
    has_skylight: bool,
) -> NDArray[numpy.float64]:
    """Add up the light that is scattered towards the viewer along each ray, front to back."""
    num_rays = ray_directions.shape[0]
    ray_colors = numpy.zeros((num_rays, 3))
    step_length = STEP_FRACTION * min(grids.cell_width_x, grids.cell_width_y, grids.cell_width_z)
    sky_color = shine_light.compute_mean_sky_color(light_params)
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
        distance = enter_distances[ray_index]
        transmittance = 1.0
        scattered_direct_light = 0.0
        scattered_skylight = 0.0
        scattered_groundlight = 0.0
        while distance < exit_distances[ray_index] and transmittance > MIN_TRANSMITTANCE:
            point = prepare_grids.move_point(origin, direction, distance)
            clear_distance = prepare_grids.get_clear_distance(point, grids)
            if clear_distance > step_length:
                distance += clear_distance
                continue
            step_size = min(step_length, exit_distances[ray_index] - distance)
            middle_point = prepare_grids.move_point(origin, direction, distance + 0.5 * step_size)
            distance += step_length
            extinction = prepare_grids.interpolate_at_point(grids.extinctions, middle_point, grids)
            if extinction == 0.0:
                continue
            light_depth = prepare_grids.interpolate_at_point(light_depths, middle_point, grids)
            step_opacity = 1.0 - numpy.exp(-extinction * step_size)
            scattered_direct_light += transmittance * step_opacity * _compute_scattered_fraction(
                light_depth,
                cos_light_angle,
                asymmetry,
                num_octaves,
            )
            if has_skylight:
                ## seen from inside a cloud, half of all directions lead to the sky, and half to the ground
                sky_depth = prepare_grids.interpolate_at_point(sky_depths, middle_point, grids)
                ground_depth = prepare_grids.interpolate_at_point(ground_depths, middle_point, grids)
                half_opacity = 0.5 * transmittance * step_opacity
                scattered_skylight += half_opacity * _compute_diffuse_fraction(sky_depth, asymmetry)
                scattered_groundlight += half_opacity * _compute_diffuse_fraction(ground_depth, asymmetry)
            transmittance *= 1.0 - step_opacity
        background_color = shine_light.compute_background_color(direction, light_params)
        for channel_index in range(3):
            ray_colors[ray_index, channel_index] = (
                scattered_direct_light * light_params.colors[shine_light.LIGHT_ROW, channel_index] +
                scattered_skylight * sky_color[channel_index] +
                scattered_groundlight * light_params.colors[shine_light.GROUND_ROW, channel_index] +
                transmittance * background_color[channel_index]
            )
    return ray_colors


##
## === SCENE
##


@dataclass(frozen=True)
class MarchedCloudScene:
    """
    A cloud lit by a light source, where light reaches the viewer after one scattering; quick enough to drag around.

    With more than one octave, it imitates light that scatters many times by adding weaker and softer copies of the first (Wrenninge, Kulla, and Lundqvist, 2013). That is a trick that looks right, not a solution.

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
        if not -1.0 < self.asymmetry < 1.0:
            raise ValueError(f"`asymmetry` must be between -1 and 1; got {self.asymmetry}.")
        if self.num_octaves < 1:
            raise ValueError(f"`num_octaves` must be at least 1; got {self.num_octaves}.")

    @cached_property
    def grids(
        self,
    ) -> CloudGrids:
        return prepare_grids.make_cloud_grids(self.cloud)

    @cached_property
    def light_depths(
        self,
    ) -> FloatArray:
        return prepare_grids.compute_depths_towards(self.lighting.light_direction, self.grids)

    @cached_property
    def sky_depths(
        self,
    ) -> FloatArray:
        return prepare_grids.compute_depths_towards((0.0, 0.0, 1.0), self.grids)

    @cached_property
    def ground_depths(
        self,
    ) -> FloatArray:
        return prepare_grids.compute_depths_towards((0.0, 0.0, -1.0), self.grids)

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the light that arrives along each ray; shape (num_rays, 3)."""
        enter_distances, exit_distances = compute_intersections.compute_box_interval(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            box=self.cloud.box,
        )
        return _march_rays(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            enter_distances=enter_distances,
            exit_distances=exit_distances,
            grids=self.grids,
            light_depths=self.light_depths,
            sky_depths=self.sky_depths,
            ground_depths=self.ground_depths,
            light_params=shine_light.make_light_params(self.lighting),
            asymmetry=self.asymmetry,
            num_octaves=self.num_octaves,
            has_skylight=self.has_skylight,
        )


## } MODULE
