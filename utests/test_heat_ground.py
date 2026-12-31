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
from cloud_renderer import generate_landscapes, heat_ground
from cloud_renderer.apply_forcing import Forcing
from cloud_renderer.domain_types import Domain
from cloud_renderer.generate_landscapes import Landscape
from cloud_renderer.heat_ground import LandscapeHeating
from cloud_renderer.rolling_domain_types import RollingDomain

##
## === HELPERS
##

EVEN_FORCING: Forcing = Forcing(
    ground_heating_w_per_m2=120.0,
    ground_evaporation_w_per_m2=350.0,
    relaxation_time_s=3600.0,
    average_wind_m_per_s=numpy.zeros(32),
)
DOMAIN: Domain = Domain(
    extents_m=(6400.0, 3200.0, 3200.0),
    num_cells=(64, 32, 32),
)
BOX: Box = Box(
    lower_corner=(-3200.0, -1600.0, 0.0),
    upper_corner=(3200.0, 1600.0, 3200.0),
)
## in light from straight above, only the type of ground makes a difference
OVERHEAD: tuple[float, float, float] = (0.0, 0.0, 1.0)


def heat_evenly_lit_ground(
    landscape: Landscape,
) -> tuple[FloatArray, FloatArray]:
    forcing = heat_ground.generate_heat_from_landscape(
        EVEN_FORCING,
        landscape_heating=LandscapeHeating(
            landscape=landscape,
            light_direction=OVERHEAD,
            contrast=1.0,
        ),
        domain=DOMAIN,
    )
    return (
        numpy.asarray(forcing.ground_heating_w_per_m2),
        numpy.asarray(forcing.ground_evaporation_w_per_m2),
    )


##
## === TEST SUITE
##


class TestGenerateHeatFromLandscape(unittest.TestCase):

    def test_large_region_keeps_its_average(
        self,
    ) -> None:
        forcing = heat_ground.generate_heat_from_landscape(
            EVEN_FORCING,
            landscape_heating=LandscapeHeating(
                landscape=Landscape(
                    hill_width_m=800.0,
                    forest_width_m=800.0,
                ),
                contrast=1.0,
            ),
            domain=Domain(
                extents_m=(80_000.0, 80_000.0, 3200.0),
                num_cells=(400, 400, 32),
            ),
        )
        self.assertAlmostEqual(float(numpy.mean(forcing.ground_heating_w_per_m2)) / 120.0, 1.0, delta=0.03)
        self.assertAlmostEqual(
            float(numpy.mean(forcing.ground_evaporation_w_per_m2)) / 350.0,
            1.0,
            delta=0.03,
        )

    def test_heating_follows_the_landscape_that_is_drawn(
        self,
    ) -> None:
        """Cells that are all lake in the drawn landscape get the least heat, and cells that are all land get more."""
        landscape = Landscape()
        heating_w_per_m2, _ = heat_evenly_lit_ground(landscape)
        landscape_surface = generate_landscapes.generate_landscape_surface(landscape, box=BOX)
        samples, first_x, first_y, spacing_m = landscape_surface.signed_distance_params[:4]
        x_values, y_values = (
            100.0 * (numpy.arange(_num_cells) + 0.5) - 50.0 * _num_cells
            for _num_cells in DOMAIN.num_cells[:2]
        )
        heights_m = numpy.array(
            [
                [
                    generate_landscapes.interpolate_height(_x, _y, samples, first_x, first_y, spacing_m)
                    for _y in y_values
                ]
                for _x in x_values
            ],
        )
        is_lake = heights_m < -60.0
        is_land = heights_m > 60.0
        self.assertGreater(numpy.count_nonzero(is_lake), 20)
        numpy.testing.assert_allclose(heating_w_per_m2[is_lake], numpy.min(heating_w_per_m2))
        self.assertGreater(
            float(numpy.min(heating_w_per_m2[is_land])),
            3.0 * float(numpy.min(heating_w_per_m2)),
        )

    def test_forest_changes_heat_and_vapour(
        self,
    ) -> None:
        """Low forest is broadleaf, so it evaporates more than grass does; on high ground it is needleleaf, and warms the air more."""
        all_ground_fractions = [
            generate_landscapes.compute_ground_fractions(_height, 0.0, _forest_value, 0.0, 300.0)
            for _height, _forest_value in ((50.0, -1.0), (50.0, 1.0), (200.0, 1.0), (-1.0, 1.0))
        ]
        self.assertEqual(
            [_ground_fractions.index(1.0) for _ground_fractions in all_ground_fractions],
            [1, 2, 3, 0],
        )
        self.assertGreater(heat_ground.BROADLEAF.relative_evaporation, heat_ground.GRASS.relative_evaporation)
        self.assertGreater(heat_ground.CONIFER.relative_heating, 1.5 * heat_ground.GRASS.relative_heating)

    def test_slopes_towards_the_light_get_more(
        self,
    ) -> None:
        """Light from +x and from -x favours opposite slopes, and both give the same as light from above on average."""
        landscape = Landscape(hill_height_m=80.0)
        overhead_w_per_m2, _ = heat_evenly_lit_ground(landscape)
        changes_w_per_m2 = [
            numpy.asarray(
                heat_ground.generate_heat_from_landscape(
                    EVEN_FORCING,
                    landscape_heating=LandscapeHeating(
                        landscape=landscape,
                        light_direction=(_sign * math.sqrt(0.5), 0.0, math.sqrt(0.5)),
                        contrast=1.0,
                    ),
                    domain=DOMAIN,
                ).ground_heating_w_per_m2,
            ) - overhead_w_per_m2 for _sign in (1.0, -1.0)
        ]
        self.assertGreater(float(numpy.max(changes_w_per_m2[0])), 10.0)
        likeness = numpy.corrcoef(changes_w_per_m2[0].ravel(), changes_w_per_m2[1].ravel())[0, 1]
        self.assertLess(likeness, -0.9)

    def test_no_contrast_is_even(
        self,
    ) -> None:
        forcing = heat_ground.generate_heat_from_landscape(
            EVEN_FORCING,
            landscape_heating=LandscapeHeating(
                landscape=Landscape(),
                contrast=0.0,
            ),
            domain=DOMAIN,
        )
        numpy.testing.assert_allclose(forcing.ground_heating_w_per_m2, 120.0)
        numpy.testing.assert_allclose(forcing.ground_evaporation_w_per_m2, 350.0)

    def test_rolling_scene_heats_with_the_landscape_in_view(
        self,
    ) -> None:
        """After any time, the part of the ring in view feels the landscape that is drawn there."""
        view_domain = Domain(
            extents_m=(3200.0, 1600.0, 3200.0),
            num_cells=(32, 16, 32),
        )
        rolling_domain = RollingDomain(
            view_domain=view_domain,
            ghost_length_m=1600.0,
        )
        landscape = Landscape(hill_width_m=900.0)
        num_passed_cells = 77
        forcing = heat_ground.generate_heat_from_landscape(
            EVEN_FORCING,
            landscape_heating=LandscapeHeating(
                landscape=landscape,
                rolling_domain=rolling_domain,
            ),
            domain=rolling_domain.air_domain,
            sim_time_s=num_passed_cells * 100.0 / rolling_domain.speed_m_per_s,
        )
        ## the same landscape, seen in a long region that stays where it is and has the same middle
        num_long_cells = 2 * num_passed_cells + 32
        long_forcing = heat_ground.generate_heat_from_landscape(
            EVEN_FORCING,
            landscape_heating=LandscapeHeating(landscape=landscape),
            domain=Domain(
                extents_m=(100.0 * num_long_cells, 1600.0, 3200.0),
                num_cells=(num_long_cells, 16, 32),
            ),
        )
        ring_indices = (num_passed_cells + numpy.arange(32)) % 48
        numpy.testing.assert_allclose(
            numpy.asarray(forcing.ground_heating_w_per_m2)[ring_indices],
            numpy.asarray(long_forcing.ground_heating_w_per_m2)[-32:],
        )

    def test_impossible_heating_is_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(ValueError, "`contrast`"):
            LandscapeHeating(
                landscape=Landscape(),
                contrast=1.5,
            )
        with self.assertRaisesRegex(ValueError, "`light_direction`"):
            LandscapeHeating(
                landscape=Landscape(),
                light_direction=(1.0, 0.0, 0.0),
            )
        with self.assertRaisesRegex(ValueError, "`forest_fraction`"):
            Landscape(forest_fraction=1.2)
        with self.assertRaisesRegex(ValueError, "`air_domain`"):
            heat_ground.generate_heat_from_landscape(
                EVEN_FORCING,
                landscape_heating=LandscapeHeating(
                    landscape=Landscape(),
                    rolling_domain=RollingDomain(view_domain=DOMAIN),
                ),
                domain=DOMAIN,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
