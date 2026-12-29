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
from hlidskjalf.scene_types import FloatArray

## local
from cloud_renderer import belt_types, show_belts
from cloud_renderer.belt_types import Belt
from cloud_renderer.domain_types import Domain

##
## === HELPERS
##

VIEW_DOMAIN: Domain = Domain(
    extents=(2000.0, 800.0, 300.0),
    num_cells=(20, 8, 3),
)
BELT: Belt = Belt(
    view_domain=VIEW_DOMAIN,
    ghost_length=500.0,
    speed=5.0,
)


def make_numbered_ring() -> FloatArray:
    """Give each cell along the ring its own amount of water, namely its place in the ring."""
    num_cells = BELT.air_domain.num_cells
    return numpy.broadcast_to(
        numpy.arange(num_cells[0], dtype=numpy.float64)[:, numpy.newaxis, numpy.newaxis],
        num_cells,
    ).copy()


def fade_even_water(
    time: float,
) -> show_belts.BeltView:
    """Fade a ring that holds as much water everywhere as a cloud can."""
    return show_belts.fade_view(
        show_belts.take_view(
            numpy.full(BELT.air_domain.num_cells, show_belts.MAX_CLOUD_WATER),
            belt=BELT,
            time=time,
        ),
        belt=BELT,
        end_width=600.0,
        edge_width=300.0,
    )


##
## === TEST SUITE
##


class TestBelt(unittest.TestCase):

    def test_air_covers_view_and_ghost_zone(
        self,
    ) -> None:
        self.assertEqual(BELT.air_domain.num_cells, (25, 8, 3))
        self.assertEqual(BELT.air_domain.extents, (2500.0, 800.0, 300.0))
        for cell_width, air_cell_width in zip(VIEW_DOMAIN.cell_widths, BELT.air_domain.cell_widths, strict=True):
            self.assertAlmostEqual(cell_width, air_cell_width)
        self.assertEqual(BELT.ghost_time, 100.0)

    def test_impossible_belt_is_rejected(
        self,
    ) -> None:
        for ghost_length, speed, message in (
            (550.0, 5.0, "whole number of cells"),
            (-100.0, 5.0, "ghost_length"),
            (500.0, 0.0, "speed"),
            (500.0, math.inf, "speed"),
        ):
            with self.subTest(ghost_length=ghost_length, speed=speed), self.assertRaisesRegex(ValueError, message):
                Belt(
                    view_domain=VIEW_DOMAIN,
                    ghost_length=ghost_length,
                    speed=speed,
                )

    def test_short_time_out_of_sight_is_described(
        self,
    ) -> None:
        self.assertEqual(
            belt_types.describe_repetition(
                Belt(
                    view_domain=VIEW_DOMAIN,
                    ghost_length=500.0,
                    speed=0.5,
                ),
            ),
            [],
        )
        [sentence] = belt_types.describe_repetition(BELT)
        self.assertIn("only out of sight for 1.7 minutes", sentence)
        self.assertIn("at least 3000 m", sentence)


class TestTakeView(unittest.TestCase):

    def test_air_moves_at_the_speed_of_the_belt(
        self,
    ) -> None:
        """Follow one cell of air: in 1 s it moves 5 m towards -x, also while the view crosses from one cell to the next."""
        ring = make_numbered_ring()
        for time in (0.0, 1.0, 19.0, 21.0, 150.0):
            view = show_belts.take_view(
                ring,
                belt=BELT,
                time=time,
            )
            place_in_view = int(numpy.flatnonzero(view.cloud_water[:, 0, 0] == 12.0)[0])
            lower_x = view.box.lower_corner[0] + 100.0 * place_in_view
            self.assertAlmostEqual(lower_x, -1000.0 + 1200.0 - 5.0 * time)
            self.assertAlmostEqual(view.box.upper_corner[0] - view.box.lower_corner[0], 2100.0)

    def test_air_comes_back_after_one_round(
        self,
    ) -> None:
        ring = make_numbered_ring()
        views = [
            show_belts.take_view(
                ring,
                belt=BELT,
                time=_time,
            ) for _time in (30.0, 530.0)
        ]
        numpy.testing.assert_array_equal(views[0].cloud_water, views[1].cloud_water)

    def test_water_must_cover_the_ring(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "whole ring"):
            show_belts.take_view(
                numpy.zeros(VIEW_DOMAIN.num_cells),
                belt=BELT,
                time=0.0,
            )


class TestFadeView(unittest.TestCase):

    def test_outside_is_clear_and_middle_stays(
        self,
    ) -> None:
        for time in (0.0, 7.0, 19.0):
            cloud_water = fade_even_water(time).cloud_water
            for side_water in (cloud_water[0], cloud_water[-1], cloud_water[:, 0], cloud_water[:, -1]):
                numpy.testing.assert_array_equal(side_water, 0.0)
            numpy.testing.assert_array_equal(cloud_water[8:13, 3:5], show_belts.MAX_CLOUD_WATER)

    def test_fade_stays_in_place_while_air_moves(
        self,
    ) -> None:
        """Just before and just after the view starts at the next cell, each place has almost the same water."""
        profiles: list[FloatArray] = []
        for time in (19.99, 20.01):
            view = fade_even_water(time)
            centers = view.box.lower_corner[0] + 100.0 * (numpy.arange(21) + 0.5)
            profiles.append(numpy.interp(numpy.linspace(-900.0, 900.0, 50), centers, view.cloud_water[:, 4, 0]))
        numpy.testing.assert_allclose(profiles[0], profiles[1], atol=1e-3 * show_belts.MAX_CLOUD_WATER)

    def test_fade_must_fit_in_view(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`edge_width`"):
            show_belts.fade_view(
                show_belts.take_view(
                    make_numbered_ring(),
                    belt=BELT,
                    time=0.0,
                ),
                belt=BELT,
                end_width=600.0,
                edge_width=500.0,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
