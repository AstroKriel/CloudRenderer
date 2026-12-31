## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from cloud_renderer import generate_noise_clouds, prepare_grids

##
## === HELPERS
##

CUMULUS_SHAPE: generate_noise_clouds.CumulusShape = generate_noise_clouds.CumulusShape()

##
## === TEST SUITE
##


class TestNoiseClouds(unittest.TestCase):

    def test_base_is_flat_and_cloud_fits_in_box(
        self,
    ) -> None:
        cloud = generate_noise_clouds.generate_cumulus(
            cumulus_shape=CUMULUS_SHAPE,
            cell_width_m=60.0,
            seed=3,
        )
        num_cells_below_base = round((CUMULUS_SHAPE.base_height_m - cloud.box.lower_corner[2]) / 60.0)
        self.assertGreater(num_cells_below_base, 0)
        self.assertGreater(float(numpy.max(cloud.extinctions_per_m)), 0.0)
        self.assertEqual(float(numpy.max(cloud.extinctions_per_m[:, :, :num_cells_below_base])), 0.0)
        for axis_index in range(3):
            edge_values = numpy.take(cloud.extinctions_per_m, [0, -1], axis=axis_index)
            numpy.testing.assert_array_equal(edge_values, 0.0)

    def test_same_seed_makes_same_cloud(
        self,
    ) -> None:
        cloud = generate_noise_clouds.generate_cumulus(
            cumulus_shape=CUMULUS_SHAPE,
            cell_width_m=100.0,
            seed=3,
        )
        same_cloud = generate_noise_clouds.generate_cumulus(
            cumulus_shape=CUMULUS_SHAPE,
            cell_width_m=100.0,
            seed=3,
        )
        other_cloud = generate_noise_clouds.generate_cumulus(
            cumulus_shape=CUMULUS_SHAPE,
            cell_width_m=100.0,
            seed=4,
        )
        numpy.testing.assert_array_equal(cloud.extinctions_per_m, same_cloud.extinctions_per_m)
        self.assertFalse(
            numpy.array_equal(
                cloud.extinctions_per_m,
                other_cloud.extinctions_per_m,
            ),
        )

    def test_jumps_never_cross_cloud(
        self,
    ) -> None:
        cloud = generate_noise_clouds.generate_cumulus(
            cumulus_shape=CUMULUS_SHAPE,
            cell_width_m=60.0,
            seed=3,
        )
        cloud_grids = prepare_grids.generate_cloud_grids(cloud)
        random_generator = numpy.random.default_rng(1)
        points = random_generator.uniform(cloud.box.lower_corner, cloud.box.upper_corner, size=(3000, 3))
        directions = random_generator.normal(size=(3000, 3))
        directions /= numpy.linalg.norm(
            directions,
            axis=1,
            keepdims=True,
        )
        num_jumps = 0
        for point, direction in zip(points, directions, strict=True):
            clear_distance = prepare_grids.get_clear_distance(tuple(point), cloud_grids)
            for fraction in [0.0, 0.5, 1.0]:
                passed_point = tuple(point + fraction * clear_distance * direction)
                is_inside = prepare_grids.get_clear_distance(passed_point, cloud_grids) >= 0.0
                if clear_distance > 0.0 and is_inside:
                    num_jumps += 1
                    extinction = prepare_grids.interpolate_at_point(
                        cloud_grids.extinctions_per_m,
                        passed_point,
                        cloud_grids,
                    )
                    self.assertEqual(extinction, 0.0)
        self.assertGreater(num_jumps, 1000)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
