from tkinter import filedialog, messagebox

import customtkinter as ctk

from mlabican.gui import constants
from mlabican.gui.experiment_service import ExperimentService
from mlabican.gui.parameter_validation import validate_parameters
from mlabican.gui.theme import ThemeColor
from mlabican.gui.yaml_export import save_yaml_configuration


class ParameterForm(ctk.CTk):
    """Graphical interface for configuring and executing FlexCon experiments."""

    def __init__(self):
        """Initialize the window and create all experiment configuration widgets."""
        super().__init__()

        ctk.set_appearance_mode('dark')

        self.experiment_service = ExperimentService()

        self.title('FlexCon - Configuração de Experimento')
        self.geometry(f'{constants.WINDOW_WIDTH}x{constants.WINDOW_HEIGHT}')
        self.resizable(False, False)
        self.configure(fg_color=ThemeColor.BACKGROUND.value)

        # Painel principal
        self.frame = ctk.CTkFrame(
            self,
            corner_radius=15,
            fg_color=ThemeColor.SURFACE.value,
        )
        self.frame.pack(
            pady=constants.PAD_Y_FRAME,
            padx=constants.PAD_X_FRAME,
            fill='both',
            expand=True,
        )

        # Cabeçalho
        self.header_frame = ctk.CTkFrame(
            self.frame,
            fg_color='transparent',
        )

        self.header_frame.pack(
            fill='x',
            padx=constants.PAD_X_FIELD,
            pady=constants.PAD_Y_TITLE,
        )

        self.header_frame.grid_columnconfigure(0, weight=1)

        # Título
        self.title_label = ctk.CTkLabel(
            self.header_frame,
            text='Configuração do Experimento',
            font=('Arial', 22, 'bold'),
            text_color=ThemeColor.TITLE.value,
        )

        self.title_label.grid(row=0, column=0, sticky='w')

        # Botão de exportação YAML
        self.button_export = ctk.CTkButton(
            self.header_frame,
            text='Salvar YAML',
            width=constants.EXPORT_BUTTON_WIDTH,
            height=constants.EXPORT_BUTTON_HEIGHT,
            font=('Arial', 11),
            fg_color=ThemeColor.SURFACE.value,
            hover_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
            border_width=1,
            border_color=ThemeColor.BORDER.value,
            command=self.export_configuration,
        )

        self.button_export.grid(
            row=0,
            column=1,
            sticky='e',
            padx=constants.PAD_X_EXPORT_BUTTON,
        )

        # Percentual de dados rotulados
        self.label_percentage = ctk.CTkLabel(
            self.frame,
            text='Percentual de Dados Rotulados (0-100)',
            font=('Arial', 12, 'bold'),
            text_color=ThemeColor.TEXT.value,
        )
        self.label_percentage.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=constants.PAD_Y_FIELD,
        )

        self.entry_percentage = ctk.CTkEntry(
            self.frame,
            placeholder_text='Ex: 50',
            width=constants.ENTRY_WIDTH,
            height=constants.ENTRY_HEIGHT,
            fg_color=ThemeColor.INPUT.value,
            border_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
        )
        self.entry_percentage.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=(0, 2),
        )

        self.percentage_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.percentage_error_label.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
        )

        # Threshold
        self.label_threshold = ctk.CTkLabel(
            self.frame,
            text='Threshold (0-1)',
            font=('Arial', 12, 'bold'),
            text_color=ThemeColor.TEXT.value,
        )
        self.label_threshold.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=constants.PAD_Y_FIELD,
        )

        self.entry_threshold = ctk.CTkEntry(
            self.frame,
            placeholder_text='Ex: 0.5',
            width=constants.ENTRY_WIDTH,
            height=constants.ENTRY_HEIGHT,
            fg_color=ThemeColor.INPUT.value,
            border_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
        )
        self.entry_threshold.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=(0, 2),
        )

        self.threshold_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.threshold_error_label.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
        )

        # Change Rate
        self.label_cr = ctk.CTkLabel(
            self.frame,
            text='CR (0-1)',
            font=('Arial', 12, 'bold'),
            text_color=ThemeColor.TEXT.value,
        )
        self.label_cr.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=constants.PAD_Y_FIELD,
        )

        self.entry_cr = ctk.CTkEntry(
            self.frame,
            placeholder_text='Ex: 0.5',
            width=constants.ENTRY_WIDTH,
            height=constants.ENTRY_HEIGHT,
            fg_color=ThemeColor.INPUT.value,
            border_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
        )
        self.entry_cr.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=(0, 2),
        )

        self.cr_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.cr_error_label.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
        )

        # Classificadores
        self.label_classifiers = ctk.CTkLabel(
            self.frame,
            text='Selecione os classificadores',
            font=('Arial', 14, 'bold'),
            text_color=ThemeColor.TITLE.value,
        )
        self.label_classifiers.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=(5, 3),
        )

        self.classifiers = constants.CLASSIFIER_NAMES
        self.classifiers_vars = {}

        self.classifier_frame = ctk.CTkFrame(
            self.frame,
            fg_color='transparent',
        )
        self.classifier_frame.pack(
            anchor='w',
            padx=constants.PAD_X_CLASSIFIERS,
        )

        for index, classifier in enumerate(self.classifiers):
            var = ctk.BooleanVar(value=False)

            checkbox = ctk.CTkCheckBox(
                self.classifier_frame,
                text=classifier,
                variable=var,
                font=('Arial', 11),
                checkbox_width=constants.CHECKBOX_SIZE,
                checkbox_height=constants.CHECKBOX_SIZE,
                fg_color=ThemeColor.PRIMARY.value,
                hover_color=ThemeColor.PRIMARY_HOVER.value,
                text_color=ThemeColor.TEXT.value,
            )

            row = index // 2
            column = index % 2

            checkbox.grid(
                row=row,
                column=column,
                padx=constants.PAD_X_CHECKBOX,
                pady=constants.PAD_Y_CLASSIFIER,
                sticky='w',
            )

            self.classifiers_vars[classifier] = var

        self.classifiers_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.classifiers_error_label.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
        )

        # Botão de execução
        self.button_confirm = ctk.CTkButton(
            self.frame,
            text='Confirmar parâmetros',
            width=constants.BUTTON_WIDTH,
            height=constants.BUTTON_HEIGHT,
            fg_color=ThemeColor.PRIMARY.value,
            hover_color=ThemeColor.PRIMARY_HOVER.value,
            command=self.collect_parameters,
        )
        self.button_confirm.pack(
            anchor='w',
            padx=constants.PAD_X_FIELD,
            pady=constants.PAD_Y_BUTTON,
        )

        # Barra de progresso
        self.progress_bar = ctk.CTkProgressBar(
            self.frame,
            width=constants.PROGRESS_WIDTH,
            height=constants.PROGRESS_HEIGHT,
            corner_radius=constants.PROGRESS_CORNER_RADIUS,
            progress_color=ThemeColor.PROGRESS.value,
            fg_color=ThemeColor.PROGRESS_BACKGROUND.value,
        )
        self.progress_bar.set(0)

        # Mensagem abaixo da barra
        self.status_label = ctk.CTkLabel(
            self.frame,
            text='',
            font=('Arial', constants.STATUS_FONT_SIZE),
            text_color=ThemeColor.TEXT.value,
            wraplength=constants.STATUS_WRAPLENGTH,
        )

    def _validate_form_parameters(self):
        """Collect and validate the parameters entered in the form.

        Returns:
            Dictionary containing validated parameters, or None if invalid.
        """
        labeled_percentage = self.entry_percentage.get()
        threshold = self.entry_threshold.get()
        cr = self.entry_cr.get()

        selected_classifiers = [
            classifier
            for classifier, var in self.classifiers_vars.items()
            if var.get()
        ]

        # Limpa mensagens anteriores
        self.percentage_error_label.configure(text='')
        self.threshold_error_label.configure(text='')
        self.cr_error_label.configure(text='')
        self.classifiers_error_label.configure(text='')

        result = validate_parameters(
            labeled_percentage,
            threshold,
            cr,
            selected_classifiers,
        )

        if 'errors' in result:
            errors = result['errors']

            self.percentage_error_label.configure(
                text=errors.get('labeled_percentage', '')
            )
            self.threshold_error_label.configure(
                text=errors.get('threshold', '')
            )
            self.cr_error_label.configure(text=errors.get('cr', ''))
            self.classifiers_error_label.configure(
                text=errors.get('classifiers', '')
            )

            return None

        return result['parameters']

    def collect_parameters(self):
        """Collect, validate, and prepare the parameters before starting execution."""
        self.status_label.configure(text='')

        parameters = self._validate_form_parameters()

        if parameters is None:
            return

        self.parameters = parameters

        # Mostra a barra somente após a validação e o clique
        self.progress_bar.set(0)
        self.progress_bar.pack(pady=constants.PAD_Y_PROGRESS)

        self.status_label.configure(
            text='Executando experimentos...',
            text_color=ThemeColor.SUCCESS.value,
        )
        self.status_label.pack(pady=constants.PAD_Y_STATUS)

        self.button_confirm.configure(
            state='disabled',
            text='Executando...',
        )

        self.experiment_service.start(
            parameters=self.parameters,
            on_progress=lambda progress: self._run_on_ui_thread(
                self.update_progress,
                progress,
            ),
            on_complete=lambda results: self._run_on_ui_thread(
                self.finish_experiments,
                results,
            ),
            on_error=lambda error: self._run_on_ui_thread(
                self.show_error,
                error,
            ),
        )

    def export_configuration(self):
        """Validate and export experiment parameters to a YAML file."""
        parameters = self._validate_form_parameters()

        if parameters is None:
            return

        file_path = filedialog.asksaveasfilename(
            title='Salvar configuração YAML',
            defaultextension='.yaml',
            filetypes=[
                ('Arquivos YAML', '*.yaml'),
                ('Arquivos YML', '*.yml'),
            ],
            initialfile='flexcon_config.yaml',
        )

        # O usuário cancelou a janela de salvamento
        if not file_path:
            return

        try:
            save_yaml_configuration(parameters, file_path)

            messagebox.showinfo(
                'Exportação concluída',
                'Configuração salva com sucesso!',
            )

        except OSError as error:
            messagebox.showerror(
                'Erro ao salvar configuração',
                f'Não foi possível salvar o arquivo:\n{error}',
            )

        except Exception as error:
            messagebox.showerror(
                'Erro na exportação',
                f'Ocorreu um erro ao gerar o YAML:\n{error}',
            )

    def update_progress(self, progress):
        """Update the progress bar with the current execution progress.

        Args:
            progress: Progress value between 0 and 1.
        """
        self.progress_bar.set(progress)

    def finish_experiments(self, results):
        """Display the successful completion message and re-enable the button.

        Args:
            results: List containing the results generated by the experiments.
        """
        self.progress_bar.set(1)

        self.status_label.configure(
            text=f'Experimentos concluídos com sucesso! '
            f'{len(results)} resultados gerados.',
            text_color=ThemeColor.SUCCESS.value,
        )

        self.button_confirm.configure(
            state='normal',
            text='Confirmar parâmetros',
        )

    def show_error(self, error):
        """Display an execution error and re-enable the confirmation button.

        Args:
            error: Error message to be displayed in the interface.
        """
        self.status_label.configure(
            text=f'Erro durante a execução: {error}',
            text_color=ThemeColor.DANGER.value,
        )

        self.button_confirm.configure(
            state='normal',
            text='Confirmar parâmetros',
        )

    def _run_on_ui_thread(self, callback, *args):
        """Schedule a callback to run safely on the main UI thread.

        Args:
            callback: Function to be executed on the UI thread.
            *args: Positional arguments passed to the callback.
        """
        self.after(0, lambda: callback(*args))
