## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from cloud_renderer import domain_types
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


class TestResizeDomain(unittest.TestCase):

    DOMAIN: Domain = Domain(
        extents_m=(9600.0, 4800.0, 12_800.0),
        num_cells=(96, 48, 128),
    )

    def test_nothing_changes_by_itself(
        self,
    ) -> None:
        self.assertEqual(domain_types.resize_domain(self.DOMAIN), self.DOMAIN)

    def test_wider_region_keeps_its_cells_and_shape(
        self,
    ) -> None:
        domain = domain_types.resize_domain(self.DOMAIN, region_width_m=19_200.0)
        self.assertEqual(domain.extents_m, (19_200.0, 9600.0, 12_800.0))
        self.assertEqual(domain.num_cells, (192, 96, 128))

    def test_smaller_cells_keep_the_region(
        self,
    ) -> None:
        domain = domain_types.resize_domain(self.DOMAIN, cell_width_m=50.0)
        self.assertEqual(domain.extents_m, self.DOMAIN.extents_m)
        self.assertEqual(domain.num_cells, (192, 96, 256))

    def test_height_need_not_be_a_whole_number_of_cells(
        self,
    ) -> None:
        domain = domain_types.resize_domain(self.DOMAIN, cell_width_m=150.0)
        self.assertEqual(domain.num_cells, (64, 32, 85))

    def test_part_of_a_cell_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "the nearest widths that can are 9520 m and 9660 m"):
            domain_types.resize_domain(self.DOMAIN, cell_width_m=140.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
