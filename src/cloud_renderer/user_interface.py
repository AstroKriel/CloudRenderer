## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import argparse
import math

from pathlib import Path
from typing import ClassVar

## personal
from huginn import (
    cmd_args,
    manage_cli,
    manage_log,
)

## local
from cloud_renderer import condition_types
from cloud_renderer.commands import (
    grow_cloud,
    view_cloud,
    view_rolling_scene,
    view_scene,
)
from cloud_renderer.domain_types import Domain
from cloud_renderer.simulate_clouds import SimulationSettings

##
## === INPUT VALUE TYPES
##

DEFAULT_CLOUD_TYPE: str = "cumulus_congestus"
CLOUD_TYPES_TEXT: str = ", ".join(condition_types.CLOUD_TYPES)
## the scientific names do not tell a newcomer what to expect; a type that is not listed here is shown by its name alone
CLOUD_TYPE_LOOKS: dict[str, str] = {
    "cumulus_humilis": "small, low puffs",
    "cumulus_mediocris": "medium puffs",
    "cumulus_congestus": "towers",
}


def _describe_cloud_types() -> str:
    """List every type of cloud, with what it looks like in plain words."""
    type_texts: list[str] = []
    for cloud_type in condition_types.CLOUD_TYPES:
        if cloud_type in CLOUD_TYPE_LOOKS:
            type_texts.append(f"{cloud_type} ({CLOUD_TYPE_LOOKS[cloud_type]})")
        else:
            type_texts.append(cloud_type)
    return ", ".join(type_texts)


def _check_cloud_type(
    text: str,
) -> str:
    if text not in condition_types.CLOUD_TYPES:
        raise argparse.ArgumentTypeError(f"cloud type must be one of {CLOUD_TYPES_TEXT}; got `{text}`.")
    return text


def _convert_str_to_cloud_path(
    text: str,
) -> Path:
    file_path = Path(text)
    is_saved_cloud = file_path.suffix == ".npz" and file_path.is_file()
    if not is_saved_cloud:
        raise argparse.ArgumentTypeError(
            f"file must be an existing `.npz` file, saved by `grow-cloud`; got `{text}`.",
        )
    return file_path


def _convert_str_to_positive_number(
    text: str,
) -> float:
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    is_finite = math.isfinite(number)
    if not (is_finite and number > 0.0):
        raise argparse.ArgumentTypeError(f"must be a number above 0; got `{text}`.")
    return number


class InputValueTypes(cmd_args.InputValueTypes):
    CLOUD_TYPE: ClassVar[cmd_args.InputValueType] = cmd_args.InputValueType(
        placeholder_name="name",
        convert_fn=_check_cloud_type,
    )
    CLOUD_PATH: ClassVar[cmd_args.InputValueType] = cmd_args.InputValueType(
        placeholder_name="path",
        convert_fn=_convert_str_to_cloud_path,
    )
    POSITIVE_NUMBER: ClassVar[cmd_args.InputValueType] = cmd_args.InputValueType(
        placeholder_name="number",
        convert_fn=_convert_str_to_positive_number,
    )


##
## === SHARED ARGUMENTS
##

_CLOUD_TYPE_ARG = cmd_args.NamedArgument(
    long_arg_name="cloud-type",
    description=f"which type of cloud to grow: {_describe_cloud_types()}; the default is {DEFAULT_CLOUD_TYPE}",
    input_value_type=InputValueTypes.CLOUD_TYPE,
    default_value=DEFAULT_CLOUD_TYPE,
)
_CHANGING_WEATHER_ARG = cmd_args.FlagArgument(
    long_arg_name="changing-weather",
    description="start with this cloud type, and keep changing to another one at random",
)
_SHOW_PERFORMANCE_ARG = cmd_args.FlagArgument(
    long_arg_name="show-performance",
    description=
    "write how fast the clouds change and are drawn in the top right corner, and once more when the window closes",
)


def _create_region_width_arg(
    *,
    domain: Domain,
    description: str,
) -> cmd_args.NamedArgument:
    return cmd_args.NamedArgument(
        long_arg_name="region-width-m",
        description=f"{description} (default: {domain.extents_m[0]:g})",
        input_value_type=InputValueTypes.POSITIVE_NUMBER,
    )


def _create_cell_width_arg(
    *,
    domain: Domain,
) -> cmd_args.NamedArgument:
    return cmd_args.NamedArgument(
        long_arg_name="cell-width-m",
        description=
        f"how wide each cell of air is, in m; half as wide shows more detail, but takes about 16 times as long to simulate (default: {domain.cell_widths_m[0]:g})",
        input_value_type=InputValueTypes.POSITIVE_NUMBER,
    )


def _create_playback_multiple_arg(
    *,
    simulation_settings: SimulationSettings,
) -> cmd_args.NamedArgument:
    return cmd_args.NamedArgument(
        long_arg_name="playback-multiple",
        description=
        f"how fast time passes: 1 is the pace we recommend, 4 is four times as fast, 0.5 is slow motion (default: {simulation_settings.playback_multiple:g})",
        input_value_type=InputValueTypes.POSITIVE_NUMBER,
    )


##
## === COMMAND TABLE
##

COMMAND_LINE_TOOL = manage_cli.CommandLineTool(
    name="cloud_renderer",
    description="grow clouds, and look at them",
    cmd_groups=[
        manage_cli.CommandGroup(
            title="Clouds that keep forming",
            cmds=[
                manage_cli.Command(
                    name="view-scene",
                    description=
                    "open a window on clouds that form and vanish by themselves; drag to rotate, drag with the right button to pan, scroll to zoom, press a number key to change the weather, and press escape to stop",
                    fn=view_scene.view_scene,
                    args=[
                        _CLOUD_TYPE_ARG,
                        _CHANGING_WEATHER_ARG,
                        _create_region_width_arg(
                            domain=view_scene.SIMULATION_SETTINGS.domain,
                            description="how wide the region is, in m, along both sides",
                        ),
                        _create_cell_width_arg(domain=view_scene.SIMULATION_SETTINGS.domain),
                        _create_playback_multiple_arg(simulation_settings=view_scene.SIMULATION_SETTINGS),
                        _SHOW_PERFORMANCE_ARG,
                    ],
                ),
                manage_cli.Command(
                    name="view-rolling-scene",
                    description=
                    "open a window on clouds that pass by above a landscape without end; the mouse and keys work as in `view-scene`",
                    fn=view_rolling_scene.view_rolling_scene,
                    args=[
                        _CLOUD_TYPE_ARG,
                        _CHANGING_WEATHER_ARG,
                        _create_region_width_arg(
                            domain=view_rolling_scene.ROLLING_DOMAIN.view_domain,
                            description="how long the region in view is, in m; it is half as wide as that",
                        ),
                        _create_cell_width_arg(domain=view_rolling_scene.ROLLING_DOMAIN.view_domain),
                        _create_playback_multiple_arg(
                            simulation_settings=view_rolling_scene.SIMULATION_SETTINGS,
                        ),
                        _SHOW_PERFORMANCE_ARG,
                    ],
                ),
            ],
        ),
        manage_cli.CommandGroup(
            title="A single cloud",
            cmds=[
                manage_cli.Command(
                    name="grow-cloud",
                    description="grow one cloud, and save it every minute in a folder inside the current one",
                    fn=grow_cloud.grow_cloud,
                    args=[_CLOUD_TYPE_ARG],
                ),
                manage_cli.Command(
                    name="view-cloud",
                    description="open a window on a cloud that `grow-cloud` saved, without growing it again",
                    fn=view_cloud.view_cloud,
                    args=[
                        cmd_args.NamedArgument(
                            long_arg_name="file-path",
                            description="the saved cloud to look at",
                            input_value_type=InputValueTypes.CLOUD_PATH,
                            is_required=True,
                        ),
                    ],
                ),
            ],
        ),
    ],
)

##
## === ENTRY POINT
##


def main() -> None:
    ## a picture on screen or a cloud on disk is its own record, so there is nothing to log to a file
    manage_log.set_log_file_path(log_file_path=None)
    manage_cli.run_cli(command_line_tool=COMMAND_LINE_TOOL)


## } MODULE
