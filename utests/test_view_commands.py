## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from cloud_renderer.commands import view_belt, view_scene

##
## === TEST SUITE
##


class TestMakePlan(unittest.TestCase):

    def test_scene_without_changes_keeps_the_plan(
        self,
    ) -> None:
        plan = view_scene.make_plan(
            region_width_m=None,
            cell_width_m=None,
            playback_multiple=None,
        )
        self.assertEqual(plan, view_scene.PLAN)

    def test_scene_takes_every_change(
        self,
    ) -> None:
        plan = view_scene.make_plan(
            region_width_m=3200.0,
            cell_width_m=200.0,
            playback_multiple=4.0,
        )
        self.assertEqual(plan.domain.num_cells, (16, 16, 64))
        self.assertEqual(plan.playback_multiple, 4.0)

    def test_belt_without_changes_keeps_everything(
        self,
    ) -> None:
        belt = view_belt.make_belt(
            region_width_m=None,
            cell_width_m=None,
        )
        self.assertEqual(belt, view_belt.BELT)
        self.assertEqual(view_belt.make_plan(belt, playback_multiple=None), view_belt.PLAN)
        self.assertEqual(view_belt.make_appearance(belt), view_belt.APPEARANCE)

    def test_belt_warms_the_air_with_the_land_of_the_new_size(
        self,
    ) -> None:
        ## 3200 m of ghost zone is not a whole number of these cells
        belt = view_belt.make_belt(
            region_width_m=4800.0,
            cell_width_m=150.0,
        )
        plan = view_belt.make_plan(belt, playback_multiple=2.0)
        self.assertEqual(belt.ghost_length_m, 3300.0)
        self.assertEqual(plan.domain, belt.air_domain)
        assert plan.land_heating is not None
        self.assertEqual(plan.land_heating.belt, belt)
        self.assertEqual(plan.playback_multiple, 2.0)
        self.assertEqual(view_belt.make_appearance(belt).end_width_m, 1200.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
