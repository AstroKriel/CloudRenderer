## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from cloud_renderer import compute_phases

##
## === TEST SUITE
##


class TestPhases(unittest.TestCase):

    def test_light_is_neither_lost_nor_gained(
        self,
    ) -> None:
        cos_angles, weights = numpy.polynomial.legendre.leggauss(200)
        for asymmetry in [-0.5, 0.0, 0.85]:
            phases = numpy.array([compute_phases.compute_phase(_cos, asymmetry) for _cos in cos_angles])
            self.assertAlmostEqual(2.0 * numpy.pi * float(numpy.sum(weights * phases)), 1.0)
            mean_cos_angle = 2.0 * numpy.pi * float(numpy.sum(weights * phases * cos_angles))
            self.assertAlmostEqual(mean_cos_angle, asymmetry)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
