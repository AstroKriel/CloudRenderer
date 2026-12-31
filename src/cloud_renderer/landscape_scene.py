## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import math

from dataclasses import dataclass
from functools import cached_property

## third-party
import numpy

## personal
from hlidskjalf.scene_types import FloatArray
from hlidskjalf.scenes.surfaces import light_types
from hlidskjalf.scenes.surfaces.light_types import LightSource
from hlidskjalf.scenes.surfaces.surface_scene import SurfaceScene
from hlidskjalf.scenes.surfaces.surface_types import Surface
from hlidskjalf.vector_operators import Vector

## local
from cloud_renderer import prepare_grids, shine_light
from cloud_renderer.marched_cloud import MarchedCloudScene

##
## === GLOBAL PARAMS
##

## so far away that the light arrives from the same direction everywhere, in m
LIGHT_DISTANCE_M: float = 1e7
## a little light from all around, so that the sides of the landscape that face away from the light source are not black
AMBIENT_BRIGHTNESS: float = 0.2
## how far away the landscape can block that light, as a fraction of the radius of its bounding ball
OCCLUSION_FRACTION: float = 0.03
## a few metres at the distance that the whole landscape is seen from; finer steps would show the grid of heights
HIT_TOLERANCE: float = 2e-4

##
## === LIGHT SOURCES
##


def _create_light_source(
    *,
    azimuth: float,
    elevation: float,
    light: Vector,
) -> LightSource:
    """Create a distant light source; `light` may be brighter than 1, which `LightSource` keeps apart from the colour."""
    brightness = max(light)
    if brightness > 0.0:
        color = (light[0] / brightness, light[1] / brightness, light[2] / brightness)
    else:
        color = (1.0, 1.0, 1.0)
    return LightSource(
        azimuth=azimuth,
        elevation=elevation,
        distance=LIGHT_DISTANCE_M,
        color=color,
        brightness=brightness,
    )


##
## === DATA TYPES
##


@dataclass(frozen=True)
class LandscapeScene:
    """
    Clouds above a landscape, which catches their shadows.

    The clouds dim the light on the ground, but light that the ground sends back up is still the same everywhere (`Lighting.ground_color`).

    Fields
    ---
    - `landscape_surface`:
        See `generate_landscapes.generate_landscape_surface`.
    """

    marched_cloud_scene: MarchedCloudScene
    landscape_surface: Surface

    def _compute_light_transmittances(
        self,
        points: FloatArray,
        light_position: Vector,
    ) -> FloatArray:
        light_distance = math.hypot(*light_position)
        return prepare_grids.compute_light_fractions(
            points,
            (
                light_position[0] / light_distance,
                light_position[1] / light_distance,
                light_position[2] / light_distance,
            ),
            self.marched_cloud_scene.cloud_grids,
            self.marched_cloud_scene.asymmetry,
        )

    @cached_property
    def surface_scene(
        self,
    ) -> SurfaceScene:
        """The landscape by itself, under the shadows of the clouds."""
        lighting = self.marched_cloud_scene.lighting
        light_red, light_green, light_blue = lighting.light_color
        return SurfaceScene(
            surfaces=[self.landscape_surface],
            light_sources=[
                _create_light_source(
                    azimuth=lighting.light_azimuth_rad + 0.5 * math.pi,  # measured from -y there, and from +x here
                    elevation=lighting.light_elevation_rad,
                    ## matt ground spreads what arrives over all directions, which leaves one part in pi for each
                    light=(light_red / math.pi, light_green / math.pi, light_blue / math.pi),
                ),
                ## the whole sky stands in as one light source overhead, so that clouds block some of it too
                _create_light_source(
                    azimuth=0.0,
                    elevation=0.5 * math.pi,
                    light=shine_light.compute_average_sky_color(shine_light.create_light_params(lighting)),
                ),
            ],
            lighting=light_types.Lighting(
                ambient_brightness=AMBIENT_BRIGHTNESS,
                occlusion_distance=OCCLUSION_FRACTION * self.landscape_surface.bounding_ball.radius,
                max_reflections=0,
            ),
            light_transmittance_fn=self._compute_light_transmittances,
            hit_tolerance=HIT_TOLERANCE,
        )

    def compute_ray_colors(
        self,
        *,
        ray_origin: FloatArray,
        ray_directions: FloatArray,
    ) -> FloatArray:
        """Compute the light that arrives along each ray; shape (num_rays, 3)."""
        traced_rays = self.surface_scene.trace_rays(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
        )
        is_landscape_hit = numpy.isfinite(traced_rays.hit_distances)
        sky_colors = shine_light.compute_background_colors(
            ray_directions,
            shine_light.create_light_params(self.marched_cloud_scene.lighting),
        )
        return self.marched_cloud_scene.draw_in_front(
            ray_origin=ray_origin,
            ray_directions=ray_directions,
            background_colors=numpy.where(is_landscape_hit[:, numpy.newaxis], traced_rays.colors, sky_colors),
            background_distances_m=traced_rays.hit_distances,
        )


## } MODULE
