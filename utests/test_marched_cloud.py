## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numpy
from hlidskjalf.scene_types import Box

## local
from cloud_renderer import compute_phases
from cloud_renderer.cloud_types import Cloud, Daylight
from cloud_renderer.marched_cloud import MarchedCloudScene

##
## === HELPERS
##

BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)
WHITE: tuple[float, float, float] = (1.0, 1.0, 1.0)

## the optical depth is 2 from side to side
CLOUD: Cloud = Cloud(
    extinctions=numpy.full((64, 64, 64), 0.02),
    box=Box(
        lower_corner=(-50.0, -50.0, 0.0),
        upper_corner=(50.0, 50.0, 100.0),
    ),
)
## the sun is straight behind a viewer who looks along +x
SUN_ONLY: Daylight = Daylight(
    sun_azimuth=math.pi,
    sun_elevation=0.0,
    sun_color=WHITE,
    zenith_color=BLACK,
    horizon_color=BLACK,
    ground_color=BLACK,
)

##
## === TEST SUITE
##


class TestMarchedCloudScene(unittest.TestCase):

    def test_single_scattering_matches_exact_answer(
        self,
    ) -> None:
        scene = MarchedCloudScene(
            cloud=CLOUD,
            daylight=SUN_ONLY,
            asymmetry=0.3,
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([-200.0, 0.0, 50.0]),
            ray_directions=numpy.array([[1.0, 0.0, 0.0]]),
        )
        ## light is dimmed on the way in and again on the way out, so the integral of exp(-2 tau) remains
        expected_color = 0.5 * (1.0 - math.exp(-4.0)) * compute_phases.compute_phase(-1.0, 0.3)
        numpy.testing.assert_allclose(ray_colors[0], expected_color, rtol=0.005)

    def test_clear_air_shows_background(
        self,
    ) -> None:
        scene = MarchedCloudScene(
            cloud=Cloud(
                extinctions=numpy.zeros((4, 4, 4)),
                box=CLOUD.box,
            ),
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([-200.0, 0.0, 50.0]),
            ray_directions=numpy.array([[1.0, 0.0, 0.0]]),
        )
        numpy.testing.assert_allclose(ray_colors[0], scene.daylight.horizon_color)

    def test_negative_extinction_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`extinctions`"):
            Cloud(
                extinctions=numpy.full((2, 2, 2), -1.0),
                box=CLOUD.box,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
