## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import shlex

from pathlib import Path

## third-party
import numpy

## personal
from huginn import manage_log, manage_shell

## local
from cloud_renderer import (
    check_regions,
    condense_water,
    condition_types,
    move_air,
    prepare_air,
)
from cloud_renderer.commands import log_messages, output_folders
from cloud_renderer.domain_types import Domain

##
## === GLOBAL PARAMS
##

DOMAIN: Domain = Domain(
    extents_m=(3520.0, 3520.0, 12_000.0),
    num_cells=(88, 88, 300),
)
NUM_MINUTES: int = 18

##
## === COMMAND
##


def get_cloud_path(
    output_dir: Path,
    *,
    minute: int,
) -> Path:
    return output_dir / f"cloud-minute={minute:02d}.npz"


def simulate_and_save_cloud(
    *,
    cloud_type: str,
    output_dir: Path,
) -> None:
    cloud_conditions = condition_types.CLOUD_TYPES[cloud_type]
    atmosphere = prepare_air.generate_atmosphere(cloud_conditions, domain=DOMAIN)
    flow_fields = prepare_air.generate_bubble_in_wind(cloud_conditions, atmosphere=atmosphere)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    with manage_log.show_progress(
        "simulating",
        total=NUM_MINUTES,
        unit="minutes (simulation time)",
    ) as progress_bar:
        for minute in range(1, NUM_MINUTES + 1):
            flow_fields = move_air.advance_until(
                flow_fields,
                atmosphere=atmosphere,
                end_time_s=60.0 * minute,
            )
            cloud_water_kg_per_kg = condense_water.compute_cloud_water(
                liquid_potential_temperature_k=flow_fields.liquid_potential_temperature_k,
                total_water_kg_per_kg=flow_fields.total_water_kg_per_kg,
                atmosphere=atmosphere,
            )
            numpy.savez_compressed(
                get_cloud_path(output_dir, minute=minute),
                cloud_water_kg_per_kg=cloud_water_kg_per_kg,
                potential_temperature_k=atmosphere.potential_temperature_k,
                total_water_kg_per_kg=atmosphere.total_water_kg_per_kg,
                surface_pressure_pa=cloud_conditions.surface_pressure_pa,
                extents_m=DOMAIN.extents_m,
            )
            progress_bar.update(
                minute,
                detail=(
                    f"max upward velocity {float(numpy.max(flow_fields.velocity_m_per_s.z_faces)):.1f} m/s,"
                    f" max cloud water {1000.0 * float(numpy.max(cloud_water_kg_per_kg)):.2f} g/kg"
                ),
            )


def simulate_cloud(
    *,
    cloud_type: str,
) -> None:
    """
    Show how a cloud forms, by simulating a single one from a warm bubble.

    The cloud is saved every minute (simulation time), in a folder inside `datasets/simulated_cloud/`, with one level for each choice. Simulating the same choices again replaces the files.
    """
    cloud_name = cloud_type.replace("_", " ")
    output_dir = output_folders.get_run_dir(
        run_type="simulated_cloud",
        cloud_type=cloud_type,
        domain=DOMAIN,
    )
    manage_log.log_task(f"simulating cloud: {cloud_name} ({NUM_MINUTES} minutes, simulation time)")
    log_messages.log_distortions(
        check_regions.describe_distortions(
            condition_types.CLOUD_TYPES[cloud_type],
            domain=DOMAIN,
            width_fix="raise the width in `DOMAIN`, in simulate_cloud.py",
            height_fix="raise the height in `DOMAIN`, in simulate_cloud.py",
        ),
    )
    manage_shell.run_fn(
        fn=simulate_and_save_cloud,
        fn_kwargs={
            "cloud_type": cloud_type,
            "output_dir": output_dir,
        },
        purpose="show how a cloud forms",
        items={"folder": output_dir},
    )
    manage_log.log_outcome(
        f"simulated cloud: {cloud_name} ({NUM_MINUTES} files saved)",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={"folder": output_dir},
    )
    last_cloud_path = shlex.quote(str(get_cloud_path(output_dir, minute=NUM_MINUTES)))
    manage_log.log_note(f"view the last one with `cloud_renderer view-cloud --file-path {last_cloud_path}`")


## } MODULE
