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
from hlidskjalf.scene_types import Box, OrbitalCamera
from hlidskjalf.views import render_pictures

## local
from cloud_renderer import compute_phase_functions
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.marched_cloud import MarchedCloudScene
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

##
## === TEST SUITE
##


class TestMarchedCloudScene(unittest.TestCase):

    def test_single_scattering_matches_exact_answer(
        self,
    ) -> None:
        scene = MarchedCloudScene(
            cloud=CLOUD,
            lighting=LIGHT_SOURCE_ONLY,
            asymmetry=0.3,
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([-200.0, 0.0, 50.0]),
            ray_directions=numpy.array([[1.0, 0.0, 0.0]]),
        )
        ## light is dimmed on the way in and again on the way out, so the integral of exp(-2 tau) remains
        expected_color = 0.5 * (1.0 -
                                math.exp(-4.0)) * compute_phase_functions.compute_phase_function(-1.0, 0.3)
        numpy.testing.assert_allclose(ray_colors[0], expected_color, rtol=0.005)

    def test_clear_air_shows_background(
        self,
    ) -> None:
        scene = MarchedCloudScene(
            cloud=Cloud(
                extinctions_per_m=numpy.zeros((4, 4, 4)),
                box=CLOUD.box,
            ),
        )
        ray_colors = scene.compute_ray_colors(
            ray_origin=numpy.array([-200.0, 0.0, 50.0]),
            ray_directions=numpy.array([[1.0, 0.0, 0.0]]),
        )
        numpy.testing.assert_allclose(ray_colors[0], scene.lighting.horizon_color)

    def test_quick_light_is_as_bright_as_accurate_light(
        self,
    ) -> None:
        offsets = numpy.linspace(-1.0, 1.0, 24)
        distances = numpy.sqrt(
            offsets[:, numpy.newaxis, numpy.newaxis]**2 + offsets[numpy.newaxis, :, numpy.newaxis]**2 +
            offsets[numpy.newaxis, numpy.newaxis, :]**2,
        )
        ## a ball with an optical depth of 32 through the middle
        ball = Cloud(
            extinctions_per_m=numpy.where(distances < 0.8, 0.4, 0.0),
            box=CLOUD.box,
        )
        orbital_camera = OrbitalCamera(
            target=(0.0, 0.0, 50.0),
            distance=300.0,
            azimuth=0.3,
            elevation=0.0,
            field_of_view=0.2,
            num_pixels_x=24,
            num_pixels_z=24,
        )
        quick_picture = render_pictures.render_picture(
            MarchedCloudScene(
                cloud=ball,
                num_octaves=8,
                has_skylight=True,
            ),
            orbital_camera=orbital_camera,
        )
        accurate_picture = render_pictures.render_picture(
            TracedCloudScene(ball),
            orbital_camera=orbital_camera,
            num_passes=60,
        )
        ## the quick light is a trick, so only the overall brightness has to agree
        self.assertAlmostEqual(
            float(numpy.mean(quick_picture)) / float(numpy.mean(accurate_picture)),
            1.0,
            delta=0.25,
        )

    def test_negative_extinction_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`extinctions_per_m`"):
            Cloud(
                extinctions_per_m=numpy.full((2, 2, 2), -1.0),
                box=CLOUD.box,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
