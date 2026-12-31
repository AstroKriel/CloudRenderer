## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numba
import numpy

## personal
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import compute_phase_functions, sample_directions

##
## === HELPERS
##


@numba.njit
def sample_many_directions(
    asymmetry: float,
    num_samples: int,
) -> FloatArray:
    numpy.random.seed(1)
    directions = numpy.empty((num_samples, 3))
    for sample_index in range(num_samples):
        direction = sample_directions.sample_scattered_direction((0.6, 0.0, -0.8), asymmetry)
        directions[sample_index, 0] = direction[0]
        directions[sample_index, 1] = direction[1]
        directions[sample_index, 2] = direction[2]
    return directions


##
## === TEST SUITE
##


class TestPhases(unittest.TestCase):

    def test_light_is_neither_lost_nor_gained(
        self,
    ) -> None:
        cos_angles, weights = numpy.polynomial.legendre.leggauss(200)
        for asymmetry in [-0.5, 0.0, 0.85]:
            phases = numpy.array(
                [compute_phase_functions.compute_phase_function(_cos, asymmetry) for _cos in cos_angles],
            )
            self.assertAlmostEqual(2.0 * numpy.pi * float(numpy.sum(weights * phases)), 1.0)
            average_cos_angle = 2.0 * numpy.pi * float(numpy.sum(weights * phases * cos_angles))
            self.assertAlmostEqual(average_cos_angle, asymmetry)

    def test_random_turns_follow_the_phase(
        self,
    ) -> None:
        num_samples = 200_000
        for asymmetry in [0.0, 0.85]:
            directions = sample_many_directions(asymmetry, num_samples)
            numpy.testing.assert_allclose(numpy.linalg.norm(directions, axis=1), 1.0)
            cos_angles = directions @ numpy.array([0.6, 0.0, -0.8])
            ## the sideways parts cancel, so the average direction is the old one, shortened
            numpy.testing.assert_allclose(
                numpy.mean(directions, axis=0),
                asymmetry * numpy.array([0.6, 0.0, -0.8]),
                atol=0.006,
            )
            expected_square = (1.0 + 2.0 * asymmetry**2) / 3.0
            self.assertAlmostEqual(float(numpy.mean(cos_angles**2)), expected_square, delta=0.003)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
