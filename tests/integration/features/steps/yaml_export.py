import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from behave import given, then, when

from mlabican.gui.parameter_form import ParameterForm


def create_form(context, parameters):
    """Create a form without initializing the Tkinter window."""
    context.form = ParameterForm.__new__(ParameterForm)
    context.form._validate_form_parameters = Mock(
        return_value=parameters
    )


@given("que o formulário possui parâmetros válidos")
def step_valid_form_parameters(context):
    context.parameters = {
        "percentage": 50,
        "threshold": 0.95,
        "cr": 0.05,
    }

    context.temp_dir = tempfile.TemporaryDirectory()
    context.yaml_path = Path(context.temp_dir.name) / "config.yaml"

    create_form(context, context.parameters)


@given("que o formulário possui parâmetros inválidos")
def step_invalid_form_parameters(context):
    create_form(context, None)


@when("o usuário solicita a exportação da configuração")
def step_export_through_form(context):
    file_path = getattr(context, "yaml_path", "")

    with (
        patch(
            "mlabican.gui.parameter_form.filedialog.asksaveasfilename",
            return_value=str(file_path),
        ) as mock_dialog,
        patch(
            "mlabican.gui.parameter_form.messagebox.showinfo"
        ) as mock_showinfo,
    ):
        context.form.export_configuration()

    context.save_dialog = mock_dialog
    context.success_message = mock_showinfo


@when("o usuário cancela a exportação")
def step_cancel_export(context):
    with patch(
        "mlabican.gui.parameter_form.filedialog.asksaveasfilename",
        return_value="",
    ) as mock_dialog:
        context.form.export_configuration()

    context.save_dialog = mock_dialog


@when("ocorre um erro de permissão ao salvar o arquivo")
def step_export_permission_error(context):
    with (
        patch(
            "mlabican.gui.parameter_form.filedialog.asksaveasfilename",
            return_value=str(context.yaml_path),
        ),
        patch(
            "mlabican.gui.parameter_form.save_yaml_configuration",
            side_effect=OSError("Erro de permissão"),
        ),
        patch(
            "mlabican.gui.parameter_form.messagebox.showerror"
        ) as mock_showerror,
    ):
        context.form.export_configuration()

    context.error_message = mock_showerror


@when("ocorre um erro inesperado durante a exportação")
def step_export_unexpected_error(context):
    with (
        patch(
            "mlabican.gui.parameter_form.filedialog.asksaveasfilename",
            return_value=str(context.yaml_path),
        ),
        patch(
            "mlabican.gui.parameter_form.save_yaml_configuration",
            side_effect=ValueError("Erro inesperado"),
        ),
        patch(
            "mlabican.gui.parameter_form.messagebox.showerror"
        ) as mock_showerror,
    ):
        context.form.export_configuration()

    context.error_message = mock_showerror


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


@then("a janela de salvamento não deve ser aberta")
def step_save_dialog_not_opened(context):
    context.save_dialog.assert_not_called()


@then("nenhum arquivo deve ser salvo")
def step_no_file_saved(context):
    assert not context.yaml_path.exists()


@then("a mensagem de erro de permissão deve ser exibida")
def step_permission_error_message(context):
    context.error_message.assert_called_once_with(
        "Erro ao salvar configuração",
        "Não foi possível salvar o arquivo:\nErro de permissão",
    )


@then("a mensagem de erro inesperado deve ser exibida")
def step_unexpected_error_message(context):
    context.error_message.assert_called_once_with(
        "Erro na exportação",
        "Ocorreu um erro ao gerar o YAML:\nErro inesperado",
    )
