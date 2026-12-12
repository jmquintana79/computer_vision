"""Command line entry points.

Examples:

    computer-vision --version
    computer-vision init                        # create the data folders
    computer-vision classification              # chapter 1: ResNet-18 vs ViT-B/16, both strategies
    computer-vision classification --models resnet18 --train-per-class 50
    computer-vision dashboards                  # rebuild the dashboards from the saved results
"""

import argparse
import logging

from computer_vision import __version__
from computer_vision.config import DATA_DIR, ensure_data_dirs

logger = logging.getLogger(__name__)

# Same as computer_vision.models.backbones.MODEL_NAMES (checked by the tests), written here so
# the CLI does not import torch just to parse its arguments
MODEL_CHOICES = ("resnet18", "vit_b_16")


def _build_parser() -> argparse.ArgumentParser:
    """Build the command line argument parser."""
    parser = argparse.ArgumentParser(prog="computer-vision", description="Computer vision tools.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create the data folders.")

    classification = commands.add_parser(
        "classification",
        help="Chapter 1: transfer learning with ResNet-18 and ViT-B/16 on cats vs dogs.",
    )
    classification.add_argument(
        "--models", nargs="+", choices=MODEL_CHOICES, default=list(MODEL_CHOICES), help="Backbones."
    )
    classification.add_argument("--train-per-class", type=int, default=100)
    classification.add_argument("--val-per-class", type=int, default=50)
    classification.add_argument("--head-epochs", type=int, default=15)
    classification.add_argument("--fine-tune-epochs", type=int, default=3)
    classification.add_argument("--batch-size", type=int, default=16)
    classification.add_argument("--seed", type=int, default=42)
    classification.add_argument("--device", default="cpu", help="Torch device (cpu, cuda...).")

    commands.add_parser("dashboards", help="Build the dashboards from the saved results.")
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
        logger.info("Data folders ready in %s", DATA_DIR)
    elif args.command == "classification":
        # Imported here: torch takes a few seconds to load and the other commands do not need it
        from computer_vision.experiments.classification import ExperimentConfig, run_pets
        from computer_vision.visualization.dashboards import build_all

        config = ExperimentConfig(
            models=tuple(args.models),
            train_per_class=args.train_per_class,
            val_per_class=args.val_per_class,
            head_epochs=args.head_epochs,
            fine_tune_epochs=args.fine_tune_epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            device=args.device,
        )
        run_pets(config)
        build_all()
    elif args.command == "dashboards":
        from computer_vision.visualization.dashboards import build_all

        build_all()
