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


class TestMakeSimulationSettings(unittest.TestCase):

    def test_scene_without_changes_keeps_the_settings(
        self,
    ) -> None:
        simulation_settings = view_scene.make_simulation_settings(
            region_width_m=None,
            cell_width_m=None,
            playback_multiple=None,
        )
        self.assertEqual(simulation_settings, view_scene.SIMULATION_SETTINGS)

    def test_scene_takes_every_change(
        self,
    ) -> None:
        simulation_settings = view_scene.make_simulation_settings(
            region_width_m=3200.0,
            cell_width_m=200.0,
            playback_multiple=4.0,
        )
        self.assertEqual(simulation_settings.domain.num_cells, (16, 16, 64))
        self.assertEqual(simulation_settings.playback_multiple, 4.0)

    def test_belt_without_changes_keeps_everything(
        self,
    ) -> None:
        belt = view_belt.make_belt(
            region_width_m=None,
            cell_width_m=None,
        )
        self.assertEqual(belt, view_belt.BELT)
        self.assertEqual(
            view_belt.make_simulation_settings(belt, playback_multiple=None), view_belt.SIMULATION_SETTINGS
        )
        self.assertEqual(view_belt.make_rolling_scene_appearance(belt), view_belt.ROLLING_SCENE_APPEARANCE)

    def test_belt_warms_the_air_with_the_land_of_the_new_size(
        self,
    ) -> None:
        ## 3200 m of ghost zone is not a whole number of these cells
        belt = view_belt.make_belt(
            region_width_m=4800.0,
            cell_width_m=150.0,
        )
        simulation_settings = view_belt.make_simulation_settings(belt, playback_multiple=2.0)
        self.assertEqual(belt.ghost_length_m, 3300.0)
        self.assertEqual(simulation_settings.domain, belt.air_domain)
        assert simulation_settings.land_heating is not None
        self.assertEqual(simulation_settings.land_heating.belt, belt)
        self.assertEqual(simulation_settings.playback_multiple, 2.0)
        self.assertEqual(view_belt.make_rolling_scene_appearance(belt).end_width_m, 1200.0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
