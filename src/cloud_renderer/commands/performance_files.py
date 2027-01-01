## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

## personal
from huginn import manage_log

## local
from cloud_renderer.commands import output_folders
from cloud_renderer.simulate_clouds import SimulationSettings

##
## === PERFORMANCE FILES
##


def create_performance_path(
    *,
    run_type: str,
    cloud_type: str,
    changing_weather: bool,
    simulation_settings: SimulationSettings,
) -> Path:
    """Name the file for the performance of a run that starts now, in the folder of that run; every run gets its own, so that runs can be compared."""
    run_dir = output_folders.get_run_dir(
        run_type=run_type,
        cloud_type=cloud_type,
        domain=simulation_settings.domain,
    )
    weather_text = str(changing_weather).lower()
    start_text = datetime.now().strftime("%Y%m%d_%H%M%S")
    return run_dir / (
        f"performance-changing_weather={weather_text}"
        f"-playback_multiple={simulation_settings.playback_multiple:g}-start_time={start_text}.csv"
    )


def log_performance(
    *,
    values: Mapping[str, str],
    file_path: Path,
) -> None:
    """Print the last measurements, and where the time series is, if the window was open for long enough to save one."""
    manage_log.log_note("performance", items=values)
    if file_path.is_file():
        manage_log.log_outcome(
            "saved performance",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={"file": file_path},
        )


## } MODULE
