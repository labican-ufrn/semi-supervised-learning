import copy
import threading

import customtkinter as ctk

from mlabican.experiment_runner import run_experiments
from mlabican.gui import constants
from mlabican.gui.parameter_validation import validate_parameters
from mlabican.gui.theme import ThemeColor


class ParameterForm(ctk.CTk):
    """Graphical interface for configuring and executing FlexCon experiments."""

    def __init__(self):
        """Initialize the window and create all experiment configuration widgets."""
        super().__init__()

        ctk.set_appearance_mode('dark')

        self.title('FlexCon - Configuração de Experimento')
        self.geometry(f'{constants.WINDOW_WIDTH}x{constants.WINDOW_HEIGHT}')
        self.minsize(constants.WINDOW_WIDTH, constants.WINDOW_HEIGHT)
        self.resizable(True, True)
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

        # Título
        self.title_label = ctk.CTkLabel(
            self.frame,
            text='Configuração do Experimento',
            font=('Arial', 22, 'bold'),
            text_color=ThemeColor.TITLE.value,
        )
        self.title_label.pack(pady=constants.PAD_Y_TITLE)

        self.subtitle_label = ctk.CTkLabel(
            self.frame,
            text='Defina os parâmetros do algoritmo',
            font=('Arial', 12),
            text_color=ThemeColor.SUBTITLE.value,
        )
        self.subtitle_label.pack(pady=constants.PAD_Y_SECTION)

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
        self.button_confirm.pack(pady=constants.PAD_Y_BUTTON)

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

    def collect_parameters(self):
        """Collect, validate, and prepare the parameters before starting execution."""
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
        self.status_label.configure(text='')

        result = validate_parameters(
            labeled_percentage,
            threshold,
            cr,
            selected_classifiers,
        )

        # Exibe os erros de validação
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

            return

        self.parameters = result['parameters']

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

        parameters = copy.deepcopy(self.parameters)

        threading.Thread(
            target=self.execute_experiments,
            args=(parameters,),
            daemon=True,
        ).start()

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

    def execute_experiments(self, parameters):
        """Run the experiments in a background thread and handle their results.

        Args:
            parameters: Validated configuration parameters for the experiments.
        """
        try:
            results = run_experiments(
                parameters,
                progress_callback=lambda progress: self._run_on_ui_thread(
                    self.update_progress,
                    progress,
                ),
            )

            print(
                f'Retorno recebido: {len(results)} resultados',
                flush=True,
            )

            self._run_on_ui_thread(self.finish_experiments, results)

        except Exception as exc:
            self._run_on_ui_thread(self.show_error, str(exc))


if __name__ == '__main__':
    app = ParameterForm()
    app.mainloop()
