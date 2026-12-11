"""Command line entry points.

Examples:

    computer-vision --version
    computer-vision init        # create the data folders
"""

import argparse
import logging

from computer_vision import __version__
from computer_vision.config import DATA_DIR, ensure_data_dirs


def _build_parser() -> argparse.ArgumentParser:
    """Build the command line argument parser."""
    parser = argparse.ArgumentParser(prog="computer-vision", description="Computer vision tools.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create the data folders.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the command line interface.

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    if args.command == "init":
        ensure_data_dirs()
        logging.getLogger(__name__).info("Data folders ready in %s", DATA_DIR)
