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

##
## === GLOBAL PARAMS
##

## in the repository, wherever the command is run from
PERFORMANCE_DIR: Path = Path(__file__).resolve().parents[3] / "performance"

##
## === PERFORMANCE FILES
##


def create_performance_path(
    cmd_name: str,
) -> Path:
    """Name the file for the performance of a run that starts now, in `PERFORMANCE_DIR`; every run gets its own, so that runs can be compared."""
    start_text = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PERFORMANCE_DIR / f"{cmd_name}-start_time={start_text}.csv"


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
