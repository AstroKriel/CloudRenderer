## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import math
import unittest

## third-party
import numba
import numpy

## personal
from hlidskjalf.scene_types import (
    Ball,
    Box,
    FloatArray,
)
from hlidskjalf.scenes.surfaces.surface_types import Surface

## local
from cloud_renderer import (
    compute_phase_functions,
    generate_landscapes,
    prepare_grids,
)
from cloud_renderer.cloud_types import Cloud, Lighting
from cloud_renderer.generate_landscapes import Landscape
from cloud_renderer.landscape_scene import AMBIENT_BRIGHTNESS, LandscapeScene
from cloud_renderer.marched_cloud import MarchedCloudScene

##
## === HELPERS
##

BLACK: tuple[float, float, float] = (0.0, 0.0, 0.0)
BOX: Box = Box(
    lower_corner=(-1000.0, -1000.0, 0.0),
    upper_corner=(1000.0, 1000.0, 1000.0),
)
OVERHEAD_LIGHT: Lighting = Lighting(
    light_elevation_rad=0.5 * math.pi,
    light_color=(3.0, 3.0, 3.0),
    zenith_color=BLACK,
    horizon_color=BLACK,
    ground_color=BLACK,
)


def create_half_cloudy_scene(
    landscape_surface: Surface,
) -> LandscapeScene:
    """Put cloud with an optical depth of 4 above the -x half of the landscape, in the top half of the box."""
    extinctions_per_m = numpy.zeros((20, 20, 20))
    extinctions_per_m[:10, :, 10:] = 4.0 / 500.0
    return LandscapeScene(
        marched_cloud_scene=MarchedCloudScene(
            cloud=Cloud(
                extinctions_per_m=extinctions_per_m,
                box=BOX,
            ),
            lighting=OVERHEAD_LIGHT,
        ),
        landscape_surface=landscape_surface,
    )


@numba.njit
def compute_floor_distance(
    _x: float,
    _y: float,
    z: float,
) -> float:
    return z


def look_down(
    scene: LandscapeScene,
    *,
    x: float,
    z: float,
) -> FloatArray:
    return scene.compute_ray_colors(
        ray_origin=numpy.array([x, 0.0, z]),
        ray_directions=numpy.array([[0.0, 0.0, -1.0]]),
    )[0]


##
## === TEST SUITE
##


class TestLandscapeScene(unittest.TestCase):

    def test_clouds_shadow_the_ground_and_hide_it(
        self,
    ) -> None:
        floor = Surface(
            signed_distance_fn=compute_floor_distance,
            bounding_ball=Ball(
                center=(0.0, 0.0, 0.0),
                radius=1500.0,
            ),
        )
        scene = create_half_cloudy_scene(floor)
        ## below the cloud, nothing is between the viewer and the ground
        sunny_color = look_down(
            scene,
            x=500.0,
            z=300.0,
        )
        shaded_color = look_down(
            scene,
            x=-500.0,
            z=300.0,
        )
        light_fraction = compute_phase_functions.compute_diffuse_fraction(
            4.0,
            scene.marched_cloud_scene.asymmetry,
        )
        numpy.testing.assert_allclose(sunny_color, 3.0 / math.pi + AMBIENT_BRIGHTNESS, rtol=1e-3)
        numpy.testing.assert_allclose(
            shaded_color,
            light_fraction * 3.0 / math.pi + AMBIENT_BRIGHTNESS,
            rtol=1e-3,
        )
        ## from above, the cloud dims the ground, and adds the light that it scatters upwards itself
        cloud_only_color = scene.marched_cloud_scene.draw_in_front(
            ray_origin=numpy.array([-500.0, 0.0, 2000.0]),
            ray_directions=numpy.array([[0.0, 0.0, -1.0]]),
            background_colors=numpy.zeros((1, 3)),
            background_distances_m=numpy.array([numpy.inf]),
        )[0]
        numpy.testing.assert_allclose(
            look_down(
                scene,
                x=-500.0,
                z=2000.0,
            ),
            cloud_only_color + math.exp(-4.0) * shaded_color,
            rtol=1e-2,
        )

    def test_landscape_hides_clouds_behind_it(
        self,
    ) -> None:
        marched_cloud_scene = create_half_cloudy_scene(
            generate_landscapes.generate_landscape_surface(Landscape(), box=BOX),
        ).marched_cloud_scene
        background_colors = numpy.array([[0.2, 0.3, 0.4]])
        colors = marched_cloud_scene.draw_in_front(
            ray_origin=numpy.array([500.0, 0.0, 750.0]),
            ray_directions=numpy.array([[-1.0, 0.0, 0.0]]),
            background_colors=background_colors,
            background_distances_m=numpy.array([400.0]),
        )
        numpy.testing.assert_allclose(colors, background_colors)


class TestLightFractions(unittest.TestCase):

    def test_slanted_light_matches_exact_answer(
        self,
    ) -> None:
        """Even cloud fills a box; the points are inside, below, and to the side of it, and one looks past it."""
        extinction = 0.002
        cloud_grids = prepare_grids.generate_cloud_grids(
            Cloud(
                extinctions_per_m=numpy.full((20, 20, 20), extinction),
                box=BOX,
            ),
        )
        slope = math.sqrt(0.5)
        light_fractions = prepare_grids.compute_light_fractions(
            numpy.array(
                [
                    [0.0, 0.0, 500.0],
                    [-500.0, 0.0, -100.0],
                    [-1400.0, 0.0, 100.0],
                    [1200.0, 0.0, 0.0],
                ],
            ),
            (slope, 0.0, slope),
            cloud_grids,
            0.85,
        )
        ## how far light runs inside the box: up to the lid, the same, from the side to the lid, and not at all
        path_lengths = numpy.array([500.0, 1000.0, 500.0, 0.0]) / slope
        numpy.testing.assert_allclose(
            light_fractions,
            1.0 / (1.0 + 0.75 * 0.15 * extinction * path_lengths),
            rtol=1e-6,
        )


class TestGenerateLandscapeSurface(unittest.TestCase):

    def test_distance_is_never_too_large(
        self,
    ) -> None:
        """Between two points, the distance to the landscape cannot change by more than how far apart they are."""
        landscape_surface = generate_landscapes.generate_landscape_surface(
            Landscape(hill_width_m=600.0),
            box=BOX,
        )
        random_generator = numpy.random.default_rng(1)
        points = random_generator.uniform(-900.0, 900.0, size=(4000, 3)) * (1.0, 1.0, 0.3)
        shifts = random_generator.normal(
            scale=10.0,
            size=points.shape,
        )
        for point, shift in zip(points, shifts, strict=True):
            distances = [
                landscape_surface.signed_distance_fn(*_point, *landscape_surface.signed_distance_params)
                for _point in (point, point + shift)
            ]
            self.assertLessEqual(abs(distances[1] - distances[0]), 1.0001 * math.hypot(*shift))

    def test_seed_sets_the_landscape(
        self,
    ) -> None:
        heights_m = [
            generate_landscapes.generate_landscape_surface(
                Landscape(seed=_seed),
                box=BOX,
            ).signed_distance_params[0] for _seed in (1, 1, 2)
        ]
        numpy.testing.assert_array_equal(heights_m[0], heights_m[1])
        self.assertGreater(float(numpy.max(numpy.abs(heights_m[0] - heights_m[2]))), 10.0)

    def test_landscape_moves_without_changing(
        self,
    ) -> None:
        """When the landscape has moved by some distance, each hill is that much further towards -x, and just as high."""
        landscape = Landscape(hill_width_m=600.0)
        heights_m: list[list[float]] = []
        for passed_distance_m, shift_x in ((1e6, 0.0), (1e6 + 300.7, -300.7)):
            landscape_surface = generate_landscapes.generate_landscape_surface(
                landscape,
                box=BOX,
                passed_distance_m=passed_distance_m,
            )
            samples, first_x, first_y, spacing_m = landscape_surface.signed_distance_params[:4]
            heights_m.append(
                [
                    generate_landscapes.interpolate_height(
                        _x + shift_x,
                        40.0,
                        samples,
                        first_x,
                        first_y,
                        spacing_m,
                    ) for _x in numpy.linspace(-600.0, 900.0, 50)
                ],
            )
        numpy.testing.assert_allclose(heights_m[0], heights_m[1], atol=1e-6)
        self.assertGreater(float(numpy.ptp(heights_m[0])), 50.0)

    def test_strips_join_without_a_seam(
        self,
    ) -> None:
        landscape = Landscape()
        ## from before x = 0, where the numbers of the strips are negative, to the middle of a strip after it
        first_sample, num_samples_x = -70, 170
        for _ in range(2):  # worked out, and then kept
            joined_grids = generate_landscapes._join_strips(  # pyright: ignore[reportPrivateUsage]
                landscape,
                first_sample=first_sample,
                num_samples_x=num_samples_x,
                lower_y_m=-50.0,
                upper_y_m=50.0,
                spacing_m=5.0,
            )
            sampled_grids = generate_landscapes._sample_landscape(  # pyright: ignore[reportPrivateUsage]
                5.0 * numpy.arange(first_sample, first_sample + num_samples_x, dtype=numpy.float64),
                numpy.arange(-50.0, 55.0, 5.0),
                landscape.hill_width_m,
                landscape.hill_height_m,
                landscape.forest_width_m,
                landscape.seed,
            )
            numpy.testing.assert_array_equal(joined_grids[0], sampled_grids[0])
            numpy.testing.assert_array_equal(joined_grids[1], sampled_grids[1])

    def test_impossible_landscape_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`hill_width_m`"):
            Landscape(hill_width_m=0.0)
        with self.assertRaisesRegex(ValueError, "`box` must be centred"):
            generate_landscapes.generate_landscape_surface(
                Landscape(),
                box=Box(
                    lower_corner=(0.0, 0.0, 0.0),
                    upper_corner=(1000.0, 1000.0, 1000.0),
                ),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
