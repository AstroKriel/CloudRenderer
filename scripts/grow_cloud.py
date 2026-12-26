## { SCRIPT
"""
Grow one type of cloud in three dimensions, and save its water every minute to `datasets/`.

Run it with `uv run scripts/grow_cloud.py towers`, or another name from `cloud_conditions.CLOUD_TYPES`. It takes a few minutes. Then look at it with `view_grown_cloud.py`.
"""

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path

## third-party
import numpy

## personal
from huginn import manage_log

## local
from cloud_renderer import cloud_conditions, condense_water, move_air

##
## === GLOBAL PARAMS
##

CELL_WIDTH: float = 40.0
NUM_CELLS_X: int = 88
NUM_CELLS_Z: int = 96
NUM_MINUTES: int = 18
DATASETS_DIR: Path = Path(__file__).parent.parent / "datasets"

##
## === PROGRAM MAIN
##


def main() -> None:
    parser = argparse.ArgumentParser(description="Grow one type of cloud.")
    parser.add_argument("cloud_type", choices=list(cloud_conditions.CLOUD_TYPES))
    cloud_type: str = parser.parse_args().cloud_type
    manage_log.set_log_file_path(log_file_path=None)
    manage_log.log_task(f"growing {cloud_type.replace('_', ' ')}")
    ## to change a condition, wrap this in `dataclasses.replace`
    conditions = cloud_conditions.CLOUD_TYPES[cloud_type]
    atmosphere = cloud_conditions.make_atmosphere(
        conditions,
        num_cells_z=NUM_CELLS_Z,
        cell_width=CELL_WIDTH,
    )
    state = cloud_conditions.start_air(
        conditions,
        atmosphere=atmosphere,
        num_cells_x=NUM_CELLS_X,
        num_cells_y=NUM_CELLS_X,
    )
    DATASETS_DIR.mkdir(exist_ok=True)
    for minute in range(1, NUM_MINUTES + 1):
        state = move_air.advance_until(
            state,
            atmosphere=atmosphere,
            end_time=60.0 * minute,
        )
        cloud_water = condense_water.compute_cloud_water(
            liquid_theta=state.liquid_theta,
            total_water=state.total_water,
            atmosphere=atmosphere,
        )
        numpy.savez_compressed(
            DATASETS_DIR / f"{cloud_type}_{minute:02d}min.npz",
            cloud_water=cloud_water,
            theta=atmosphere.theta,
            total_water=atmosphere.total_water,
            surface_pressure=conditions.surface_pressure,
            cell_width=CELL_WIDTH,
        )
        manage_log.log_note(
            f"{minute} min: fastest updraft {float(numpy.max(state.velocity.z_faces)):.1f} m/s,"
            f" most cloud water {1000.0 * float(numpy.max(cloud_water)):.2f} g/kg",
        )
    manage_log.log_outcome(
        f"saved the cloud in {DATASETS_DIR}",
        status=manage_log.OutcomeStatus.SUCCESS,
    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
