## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import contextlib
import inspect
import io
import tempfile
import unittest

from pathlib import Path
from unittest import mock

## personal
from huginn import manage_cli, manage_log

## local
from cloud_renderer import condition_types, user_interface
from cloud_renderer.commands import (
    output_folders,
    simulate_cloud,
    view_cloud,
)
from cloud_renderer.domain_types import Domain

##
## === HELPERS
##


def run_tool(
    *argv: str,
) -> str:
    """Run the tool, and return everything it prints."""
    output = io.StringIO()
    manage_log.set_log_file_path(log_file_path=None)
    with (
        contextlib.redirect_stdout(output),
        contextlib.redirect_stderr(output),
        contextlib.suppress(SystemExit),
    ):
        manage_cli.run_cli(
            command_line_tool=user_interface.COMMAND_LINE_TOOL,
            argv=argv,
        )
    return output.getvalue()


##
## === TEST SUITE
##


class TestUserInterface(unittest.TestCase):

    def test_every_cmd_fn_takes_exactly_its_args(
        self,
    ) -> None:
        for cmd in user_interface.COMMAND_LINE_TOOL.all_cmds:
            fn_param_names = set(inspect.signature(cmd.fn).parameters)
            self.assertEqual(fn_param_names, {_arg.param_name for _arg in cmd.args}, cmd.name)

    def test_every_cmd_is_in_a_group(
        self,
    ) -> None:
        listed_cmds = user_interface.COMMAND_LINE_TOOL.all_cmds
        module_values: list[object] = list(vars(user_interface).values())
        for value in module_values:
            if isinstance(value, manage_cli.Command):
                self.assertIn(value, listed_cmds, value.name)

    def test_help_lists_every_cloud_type(
        self,
    ) -> None:
        for cmd_name in ("view-scene", "view-rolling-scene", "simulate-cloud"):
            help_text = run_tool(cmd_name, "--help")
            for cloud_type in condition_types.CLOUD_TYPES:
                self.assertIn(cloud_type, help_text)

    def test_wrong_name_lists_the_options(
        self,
    ) -> None:
        output = run_tool("simulate-cloud", "--cloud-type", "tower")
        self.assertIn(
            "cloud type must be one of cumulus_humilis, cumulus_mediocris, cumulus_congestus; got `tower`.",
            output,
        )

    def test_sizes_must_be_above_zero(
        self,
    ) -> None:
        for text in ("0", "-100", "wide", "inf"):
            output = run_tool("view-scene", f"--cell-width-m={text}")
            self.assertIn(f"must be a number above 0; got `{text}`.", output)

    def test_missing_file_is_rejected(
        self,
    ) -> None:
        output = run_tool("view-cloud", "--file-path", "nowhere.npz")
        self.assertIn("got `nowhere.npz`.", output)

    def test_simulated_cloud_can_be_loaded_again(
        self,
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary_dir,
            tempfile.TemporaryDirectory() as current_dir,
            contextlib.chdir(current_dir),
            mock.patch.object(output_folders, "DATASETS_DIR", Path(temporary_dir)),
            mock.patch.multiple(
                simulate_cloud,
                DOMAIN=Domain(
                    extents_m=(1600.0, 1600.0, 3200.0),
                    num_cells=(8, 8, 16),
                ),
                NUM_MINUTES=2,
            ),
        ):
            run_tool("--dry-run", "simulate-cloud", "--cloud-type", "cumulus_mediocris")
            self.assertEqual(list(Path(temporary_dir).iterdir()), [])
            output = run_tool("simulate-cloud", "--cloud-type", "cumulus_mediocris")
            self.assertIn("domain too narrow: 1600 m", output)
            output_dir = (
                Path(temporary_dir) / "simulated_cloud" / "cloud_type=cumulus_mediocris" /
                "extents_m=1600x1600x3200" / "num_cells=8x8x16"
            )
            file_paths = sorted(output_dir.iterdir())
            self.assertEqual(
                [_file_path.name for _file_path in file_paths],
                ["cloud-minute=01.npz", "cloud-minute=02.npz"],
            )
            self.assertIn(f"--file-path {file_paths[-1]}`", output)
            ## nothing lands where the command is run from
            self.assertEqual(list(Path(current_dir).iterdir()), [])
            scene = view_cloud.load_scene(file_paths[-1])
            self.assertEqual(scene.cloud.extinctions_per_m.shape, (8, 8, 16))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
