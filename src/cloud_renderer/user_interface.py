## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import argparse
from pathlib import Path
from typing import ClassVar

## personal
from huginn import (
    cmd_args,
    manage_cli,
    manage_log,
)

## local
from cloud_renderer import cloud_conditions
from cloud_renderer.commands import (
    grow_cloud,
    view_belt,
    view_cloud,
    view_scene,
)

##
## === INPUT VALUE TYPES
##

DEFAULT_CLOUD_TYPE: str = "towers"
CLOUD_TYPES_TEXT: str = ", ".join(cloud_conditions.CLOUD_TYPES)


def _check_cloud_type(
    text: str,
) -> str:
    if text not in cloud_conditions.CLOUD_TYPES:
        raise argparse.ArgumentTypeError(f"cloud type must be one of {CLOUD_TYPES_TEXT}; got `{text}`.")
    return text


def _convert_str_to_cloud_path(
    text: str,
) -> Path:
    file_path = Path(text)
    if file_path.suffix != ".npz" or not file_path.is_file():
        raise argparse.ArgumentTypeError(
            f"file must be an existing `.npz` file, saved by `grow-cloud`; got `{text}`.",
        )
    return file_path


class InputValueTypes(cmd_args.InputValueTypes):
    CLOUD_TYPE: ClassVar[cmd_args.InputValueType] = cmd_args.InputValueType(
        placeholder_name="name",
        convert_fn=_check_cloud_type,
    )
    CLOUD_PATH: ClassVar[cmd_args.InputValueType] = cmd_args.InputValueType(
        placeholder_name="path",
        convert_fn=_convert_str_to_cloud_path,
    )


##
## === SHARED ARGUMENTS
##

_CLOUD_TYPE_ARG = cmd_args.NamedArgument(
    long_arg_name="cloud-type",
    description=f"which conditions the clouds grow in: {CLOUD_TYPES_TEXT} (default: {DEFAULT_CLOUD_TYPE})",
    input_value_type=InputValueTypes.CLOUD_TYPE,
    default_value=DEFAULT_CLOUD_TYPE,
)
_CHANGING_WEATHER_ARG = cmd_args.FlagArgument(
    long_arg_name="changing-weather",
    description="start with this cloud type, and keep changing to another one at random",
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
                    args=[_CLOUD_TYPE_ARG, _CHANGING_WEATHER_ARG],
                ),
                manage_cli.Command(
                    name="view-belt",
                    description=
                    "open a window on clouds that pass by above a landscape without end; the mouse and keys work as in `view-scene`",
                    fn=view_belt.view_belt,
                    args=[_CLOUD_TYPE_ARG, _CHANGING_WEATHER_ARG],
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
