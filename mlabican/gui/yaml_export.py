import os
from pathlib import Path

import yaml


def save_yaml_configuration(
    parameters: dict[str, float | int | list[str]],
    file_path: str | os.PathLike[str],
) -> None:
    """Save experiment parameters to a YAML configuration file.

    Args:
        parameters: Dictionary containing validated experiment parameters.
        file_path: Destination path for the YAML file.
    """
    path = Path(file_path)

    with path.open('w', encoding='utf-8') as file:
        yaml.safe_dump(
            parameters,
            file,
            allow_unicode=True,
            sort_keys=False,
        )
