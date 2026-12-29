## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from cloud_renderer.domain_types import Domain

##
## === TEST SUITE
##


class TestDomain(unittest.TestCase):

    def test_cell_widths_follow_from_extents_and_num_cells(
        self,
    ) -> None:
        domain = Domain(
            extents_m=(3200.0, 6400.0, 4000.0),
            num_cells=(64, 64, 100),
        )
        self.assertEqual(domain.cell_widths_m, (50.0, 100.0, 40.0))

    def test_impossible_regions_are_rejected(
        self,
    ) -> None:
        extents_m = (3200.0, 3200.0, 4000.0)
        num_cells = (64, 64, 80)
        for wrong_extents in [(3200.0, 0.0, 4000.0), (3200.0, -1.0, 4000.0), (3200.0, float("nan"), 4000.0)]:
            with self.assertRaisesRegex(ValueError, r"`extents_m\[1\]`"):
                Domain(
                    extents_m=wrong_extents,
                    num_cells=num_cells,
                )
        with self.assertRaisesRegex(ValueError, r"`num_cells\[2\]`"):
            Domain(
                extents_m=extents_m,
                num_cells=(64, 64, 0),
            )
        with self.assertRaisesRegex(TypeError, r"`num_cells\[0\]`"):
            Domain(
                extents_m=extents_m,
                num_cells=(64.5, 64, 80),  # pyright: ignore[reportArgumentType]
            )
        with self.assertRaisesRegex(ValueError, "`extents_m`"):
            Domain(
                extents_m=(3200.0, 4000.0),  # pyright: ignore[reportArgumentType]
                num_cells=num_cells,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
