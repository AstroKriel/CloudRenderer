## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from cloud_renderer.commands import view_rolling_scene, view_scene

##
## === TEST SUITE
##


class TestCreateSimulationSettings(unittest.TestCase):

    def test_scene_without_changes_keeps_the_settings(
        self,
    ) -> None:
        simulation_settings = view_scene.create_simulation_settings(
            region_width_m=None,
            cell_width_m=None,
            playback_multiple=None,
        )
        self.assertEqual(simulation_settings, view_scene.SIMULATION_SETTINGS)

    def test_scene_takes_every_change(
        self,
    ) -> None:
        simulation_settings = view_scene.create_simulation_settings(
            region_width_m=3200.0,
            cell_width_m=200.0,
            playback_multiple=4.0,
        )
        self.assertEqual(simulation_settings.domain.num_cells, (16, 16, 64))
        self.assertEqual(simulation_settings.playback_multiple, 4.0)

    def test_rolling_scene_without_changes_keeps_everything(
        self,
    ) -> None:
        rolling_domain = view_rolling_scene.create_rolling_domain(
            region_width_m=None,
            cell_width_m=None,
        )
        self.assertEqual(rolling_domain, view_rolling_scene.ROLLING_DOMAIN)
        self.assertEqual(
            view_rolling_scene.create_simulation_settings(rolling_domain, playback_multiple=None),
            view_rolling_scene.SIMULATION_SETTINGS,
        )
        self.assertEqual(
            view_rolling_scene.create_rolling_scene_appearance(rolling_domain),
            view_rolling_scene.ROLLING_SCENE_APPEARANCE,
        )

    def test_rolling_scene_warms_the_air_with_the_landscape_of_the_new_size(
        self,
    ) -> None:
        ## 3200 m of ghost zone is not a whole number of these cells
        rolling_domain = view_rolling_scene.create_rolling_domain(
            region_width_m=4800.0,
            cell_width_m=150.0,
        )
        simulation_settings = view_rolling_scene.create_simulation_settings(
            rolling_domain,
            playback_multiple=2.0,
        )
        self.assertEqual(rolling_domain.ghost_length_m, 3300.0)
        self.assertEqual(simulation_settings.domain, rolling_domain.air_domain)
        assert simulation_settings.landscape_heating is not None
        self.assertEqual(simulation_settings.landscape_heating.rolling_domain, rolling_domain)
        self.assertEqual(simulation_settings.playback_multiple, 2.0)
        self.assertEqual(
            view_rolling_scene.create_rolling_scene_appearance(rolling_domain).end_fade_width_m,
            1200.0,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
