import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from behave import given, then, when

from mlabican.gui.parameter_form import ParameterForm


@given("que o formulário possui parâmetros válidos")
def step_valid_form_parameters(context):
    context.parameters = {
        "percentage": 50,
        "threshold": 0.95,
        "cr": 0.05,
    }

    context.temp_dir = tempfile.TemporaryDirectory()
    context.yaml_path = Path(context.temp_dir.name) / "config.yaml"

    # Cria o formulário sem inicializar a janela Tkinter.
    context.form = ParameterForm.__new__(ParameterForm)

    # Simula a validação do formulário.
    context.form._validate_form_parameters = Mock(
        return_value=context.parameters
    )


@when("o usuário solicita a exportação da configuração")
def step_export_through_form(context):
    with (
        patch(
            "mlabican.gui.parameter_form.filedialog.asksaveasfilename",
            return_value=str(context.yaml_path),
        ),
        patch(
            "mlabican.gui.parameter_form.messagebox.showinfo"
        ) as mock_showinfo,
    ):
        context.form.export_configuration()

    context.success_message = mock_showinfo


@then("a configuração deve ser salva")
def step_configuration_saved(context):
    assert context.yaml_path.exists()

    with context.yaml_path.open(encoding="utf-8") as file:
        exported_parameters = yaml.safe_load(file)

    assert exported_parameters == context.parameters


@then("uma mensagem de sucesso deve ser exibida")
def step_success_message(context):
    context.success_message.assert_called_once_with(
        "Exportação concluída",
        "Configuração salva com sucesso!",
    )
