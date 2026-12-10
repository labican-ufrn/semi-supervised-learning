import yaml


def save_yaml_configuration(parameters, file_path):
    """Save experiment parameters to a YAML configuration file.

    Args:
        parameters: Dictionary containing validated experiment parameters.
        file_path: Destination path for the YAML file.
    """
    with open(file_path, 'w', encoding='utf-8') as file:
        yaml.safe_dump(
            parameters,
            file,
            allow_unicode=True,
            sort_keys=False,
        )
