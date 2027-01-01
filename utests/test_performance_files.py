## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from cloud_renderer.commands import output_folders, performance_files
from cloud_renderer.domain_types import Domain
from cloud_renderer.simulate_clouds import SimulationSettings

##
## === TEST SUITE
##


class TestCreatePerformancePath(unittest.TestCase):

    def test_path_holds_every_choice(
        self,
    ) -> None:
        file_path = performance_files.create_performance_path(
            run_type="scene",
            cloud_type="cumulus_humilis",
            changing_weather=True,
            simulation_settings=SimulationSettings(
                domain=Domain(
                    extents_m=(3200.0, 3200.0, 6400.0),
                    num_cells=(32, 32, 64),
                ),
                playback_multiple=0.5,
            ),
        )
        self.assertEqual(
            file_path.parent.relative_to(output_folders.DATASETS_DIR).as_posix(),
            "scene/cloud_type=cumulus_humilis/extents_m=3200x3200x6400/num_cells=32x32x64",
        )
        self.assertRegex(
            file_path.name,
            r"^performance-changing_weather=true-playback_multiple=0\.5-start_time=\d{8}_\d{6}\.csv$",
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
