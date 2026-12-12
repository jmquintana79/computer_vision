import pytest

from computer_vision import __version__
from computer_vision.scripts import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_command_is_required() -> None:
    with pytest.raises(SystemExit):
        main([])


def test_model_choices_match_the_backbones() -> None:
    from computer_vision.models.backbones import MODEL_NAMES
    from computer_vision.scripts import MODEL_CHOICES

    assert MODEL_CHOICES == MODEL_NAMES


def test_classification_command_parses() -> None:
    from computer_vision.scripts import _build_parser

    args = _build_parser().parse_args(["classification", "--models", "resnet18"])
    assert (args.models, args.train_per_class) == (["resnet18"], 100)
