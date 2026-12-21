import tempfile
import unittest
from pathlib import Path

import yaml

from mlabican.gui.yaml_export import save_yaml_configuration


class TestYamlExport(unittest.TestCase):

    def test_save_yaml_configuration(self):
        parameters = {
            'labeled_percentage': 30.0,
            'threshold': 0.8,
            'cr': 0.5,
            'classifiers': ['KNN', 'Random Forest'],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / 'config.yaml'

            save_yaml_configuration(parameters, file_path)

            self.assertTrue(file_path.exists())

            with open(file_path, encoding='utf-8') as file:
                saved_parameters = yaml.safe_load(file)

            self.assertEqual(saved_parameters, parameters)

    def test_save_yaml_preserves_unicode(self):
        parameters = {
            'classifiers': ['Naive Bayes'],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / 'config.yaml'

            save_yaml_configuration(parameters, file_path)

            content = file_path.read_text(encoding='utf-8')

            self.assertIn('Naive Bayes', content)


if __name__ == '__main__':
    unittest.main()
