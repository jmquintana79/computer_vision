"""Project settings read from the ``.env`` file."""

from dotenv import dotenv_values, find_dotenv


def get(verbose: bool = False) -> dict[str, str | None]:
    """Get the project config values from the closest ``.env`` file.

    Args:
        verbose: Print the ``.env`` path and the values found.

    Returns:
        Dictionary with every variable of the ``.env`` file and its value.
    """
    # Searched upwards from the current working directory
    dotenv_path = find_dotenv(usecwd=True)
    config = dotenv_values(dotenv_path)
    if verbose:
        print(f'[info] ".env" path: "{dotenv_path}"')
        print("[info] config variables:")
        for key, value in config.items():
            print(f'"{key}": {value}')
    return config
