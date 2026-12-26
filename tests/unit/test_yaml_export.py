import tempfile
import unittest
from pathlib import Path

import yaml

from mlabican.gui.yaml_export import save_yaml_configuration


class TestYamlExport(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_path = Path(self.temp_dir.name) / 'config.yaml'

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_save_yaml_configuration(self):
        parameters = {
            'labeled_percentage': 30.0,
            'threshold': 0.8,
            'cr': 0.5,
            'classifiers': ['KNN', 'Random Forest'],
        }

        save_yaml_configuration(parameters, self.output_path)

        self.assertTrue(self.output_path.exists())

        self.assertEqual(
            yaml.safe_load(self.output_path.read_text(encoding='utf-8')),
            parameters,
        )

    def test_save_yaml_preserves_unicode(self):
        parameters = {
            'classifiers': ['Naïve Bayes'],
        }

        save_yaml_configuration(parameters, self.output_path)

        content = self.output_path.read_text(encoding='utf-8')

        self.assertIn('Naïve Bayes', content)


if __name__ == '__main__':
    unittest.main()
