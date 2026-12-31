## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numpy

## personal
from hlidskjalf.scene_types import Box, FloatArray

## local
from cloud_renderer import compute_phase_functions
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.traced_cloud import TracedCloudScene

##
## === HELPERS
##

BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)
WHITE: tuple[float, float, float] = (1.0, 1.0, 1.0)

## the optical depth is 2 from side to side
CLOUD: Cloud = Cloud(
    extinctions_per_m=numpy.full((64, 64, 64), 0.02),
    box=Box(
        lower_corner=(-50.0, -50.0, 0.0),
        upper_corner=(50.0, 50.0, 100.0),
    ),
)
## the light source is straight behind a viewer who looks along +x
LIGHT_SOURCE_ONLY: Lighting = Lighting(
    light_azimuth_rad=math.pi,
    light_elevation_rad=0.0,
    light_color=WHITE,
    zenith_color=BLACK,
    horizon_color=BLACK,
    ground_color=BLACK,
)
UNIFORM_LIGHT: Lighting = Lighting(
    light_color=BLACK,
    zenith_color=WHITE,
    horizon_color=WHITE,
    ground_color=WHITE,
)


def trace_one_ray(
    scene: TracedCloudScene,
    *,
    num_paths: int,
) -> FloatArray:
    """Follow many paths that all start along +x, through the middle of the cloud."""
    return scene.compute_ray_colors(
        ray_origin=numpy.array([-200.0, 0.0, 50.0]),
        ray_directions=numpy.tile([1.0, 0.0, 0.0], (num_paths, 1)),
    )


##
## === TEST SUITE
##


class TestTracedCloudScene(unittest.TestCase):

    def test_single_scattering_matches_exact_answer(
        self,
    ) -> None:
        scene = TracedCloudScene(
            cloud=CLOUD,
            lighting=LIGHT_SOURCE_ONLY,
            asymmetry=0.3,
            max_scatterings=1,
        )
        ray_colors = trace_one_ray(scene, num_paths=200_000)
        ## light is dimmed on the way in and again on the way out, so the integral of exp(-2 tau) remains
        expected_color = 0.5 * (1.0 -
                                math.exp(-4.0)) * compute_phase_functions.compute_phase_function(-1.0, 0.3)
        self.assertAlmostEqual(float(numpy.mean(ray_colors)) / expected_color, 1.0, delta=0.01)

    def test_cloud_vanishes_in_uniform_light(
        self,
    ) -> None:
        ## droplets absorb nothing, so every path ends outside, where all directions look the same
        scene = TracedCloudScene(
            cloud=CLOUD,
            lighting=UNIFORM_LIGHT,
        )
        numpy.testing.assert_allclose(trace_one_ray(scene, num_paths=1000), 1.0)

    def test_noise_is_repeatable_but_changes_between_pictures(
        self,
    ) -> None:
        scene = TracedCloudScene(cloud=CLOUD)
        first_colors = trace_one_ray(scene, num_paths=50)
        same_colors = trace_one_ray(TracedCloudScene(cloud=CLOUD), num_paths=50)
        next_colors = trace_one_ray(scene, num_paths=50)
        numpy.testing.assert_array_equal(first_colors, same_colors)
        self.assertFalse(
            numpy.array_equal(
                first_colors,
                next_colors,
            ),
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
