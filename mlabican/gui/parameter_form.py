import threading

import customtkinter as ctk

from mlabican.experiment_runner import run_experiments
from mlabican.gui.parameter_validation import validate_parameters
from mlabican.gui.theme import ThemeColor


class ParameterForm(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode('dark')

        self.title('FlexCon - Configuração de Experimento')
        self.geometry('650x650')
        self.minsize(650, 650)
        self.resizable(True, True)
        self.configure(fg_color=ThemeColor.BACKGROUND.value)

        # Painel principal
        self.frame = ctk.CTkFrame(
            self,
            corner_radius=15,
            fg_color=ThemeColor.SURFACE.value,
        )
        self.frame.pack(pady=12, padx=40, fill='both', expand=True)

        # Título
        self.title_label = ctk.CTkLabel(
            self.frame,
            text='Configuração do Experimento',
            font=('Arial', 22, 'bold'),
            text_color=ThemeColor.TITLE.value,
        )
        self.title_label.pack(pady=(12, 2))

        self.subtitle_label = ctk.CTkLabel(
            self.frame,
            text='Defina os parâmetros do algoritmo',
            font=('Arial', 12),
            text_color=ThemeColor.SUBTITLE.value,
        )
        self.subtitle_label.pack(pady=(0, 8))

        # Percentual de dados rotulados
        self.label_percentage = ctk.CTkLabel(
            self.frame,
            text='Percentual de Dados Rotulados (0-100)',
            font=('Arial', 12, 'bold'),
            text_color=ThemeColor.TEXT.value,
        )
        self.label_percentage.pack(anchor='w', padx=65, pady=(2, 1))

        self.entry_percentage = ctk.CTkEntry(
            self.frame,
            placeholder_text='Ex: 50',
            width=390,
            height=32,
            fg_color=ThemeColor.INPUT.value,
            border_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
        )
        self.entry_percentage.pack(anchor='w', padx=65, pady=(0, 2))

        self.percentage_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.percentage_error_label.pack(anchor='w', padx=65)

        # Threshold
        self.label_threshold = ctk.CTkLabel(
            self.frame,
            text='Threshold (0-1)',
            font=('Arial', 12, 'bold'),
            text_color=ThemeColor.TEXT.value,
        )
        self.label_threshold.pack(anchor='w', padx=65, pady=(2, 1))

        self.entry_threshold = ctk.CTkEntry(
            self.frame,
            placeholder_text='Ex: 0.5',
            width=390,
            height=32,
            fg_color=ThemeColor.INPUT.value,
            border_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
        )
        self.entry_threshold.pack(anchor='w', padx=65, pady=(0, 2))

        self.threshold_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.threshold_error_label.pack(anchor='w', padx=65)

        # Change Rate
        self.label_cr = ctk.CTkLabel(
            self.frame,
            text='CR (0-1)',
            font=('Arial', 12, 'bold'),
            text_color=ThemeColor.TEXT.value,
        )
        self.label_cr.pack(anchor='w', padx=65, pady=(2, 1))

        self.entry_cr = ctk.CTkEntry(
            self.frame,
            placeholder_text='Ex: 0.5',
            width=390,
            height=32,
            fg_color=ThemeColor.INPUT.value,
            border_color=ThemeColor.BORDER.value,
            text_color=ThemeColor.TEXT.value,
        )
        self.entry_cr.pack(anchor='w', padx=65, pady=(0, 2))

        self.cr_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.cr_error_label.pack(anchor='w', padx=65)

        # Classificadores
        self.label_classifiers = ctk.CTkLabel(
            self.frame,
            text='Selecione os classificadores',
            font=('Arial', 14, 'bold'),
            text_color=ThemeColor.TITLE.value,
        )
        self.label_classifiers.pack(anchor='w', padx=65, pady=(5, 3))

        self.classifiers = [
            'KNN',
            'Naive Bayes',
            'Decision Tree',
            'Random Forest',
            'Logistic Regression',
            'Neural Network',
        ]

        self.classifiers_vars = {}

        self.classifier_frame = ctk.CTkFrame(
            self.frame,
            fg_color='transparent',
        )
        self.classifier_frame.pack(anchor='w', padx=65)

        for index, classifier in enumerate(self.classifiers):
            var = ctk.BooleanVar(value=False)

            checkbox = ctk.CTkCheckBox(
                self.classifier_frame,
                text=classifier,
                variable=var,
                font=('Arial', 11),
                checkbox_width=18,
                checkbox_height=18,
                fg_color=ThemeColor.PRIMARY.value,
                hover_color=ThemeColor.PRIMARY_HOVER.value,
                text_color=ThemeColor.TEXT.value,
            )

            row = index // 2
            column = index % 2

            checkbox.grid(
                row=row,
                column=column,
                padx=(0, 30),
                pady=3,
                sticky='w',
            )

            self.classifiers_vars[classifier] = var

        self.classifiers_error_label = ctk.CTkLabel(
            self.frame,
            text='',
            text_color=ThemeColor.DANGER.value,
            font=('Arial', 10),
        )
        self.classifiers_error_label.pack(anchor='w', padx=65)

        # Botão de execução
        self.button_confirm = ctk.CTkButton(
            self.frame,
            text='Confirmar parâmetros',
            width=390,
            height=36,
            fg_color=ThemeColor.PRIMARY.value,
            hover_color=ThemeColor.PRIMARY_HOVER.value,
            command=self.collect_parameters,
        )
        self.button_confirm.pack(pady=(7, 5))

        # Barra de progresso
        self.progress_bar = ctk.CTkProgressBar(
            self.frame,
            width=390,
            height=14,
            corner_radius=8,
            progress_color=ThemeColor.PROGRESS.value,
            fg_color=ThemeColor.PROGRESS_BACKGROUND.value,
        )
        self.progress_bar.set(0)

        # Mensagem abaixo da barra
        self.status_label = ctk.CTkLabel(
            self.frame,
            text='',
            font=('Arial', 11),
            text_color=ThemeColor.TEXT.value,
            wraplength=450,
        )

    def collect_parameters(self):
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
        self.progress_bar.pack(pady=(5, 2))
        self.status_label.configure(
            text='Executando experimentos...',
            text_color=ThemeColor.SUCCESS.value,
        )
        self.status_label.pack(pady=(0, 5))

        self.button_confirm.configure(
            state='disabled',
            text='Executando...',
        )

        threading.Thread(
            target=self.execute_experiments,
            daemon=True,
        ).start()

    def update_progress(self, progress):
        self.progress_bar.set(progress)

    def finish_experiments(self, results):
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
        self.status_label.configure(
            text=f'Erro durante a execução: {error}',
            text_color=ThemeColor.DANGER.value,
        )

        self.button_confirm.configure(
            state='normal',
            text='Confirmar parâmetros',
        )

    def execute_experiments(self):
        try:
            results = run_experiments(
                self.parameters,
                progress_callback=lambda progress: self.after(
                    0,
                    lambda p=progress: self.update_progress(p),
                ),
            )

            print(
                f'Retorno recebido: {len(results)} resultados',
                flush=True,
            )

            self.after(
                0,
                lambda: self.finish_experiments(results),
            )

        except Exception as exc:
            self.after(
                0,
                lambda error=str(exc): self.show_error(error),
            )


if __name__ == '__main__':
    app = ParameterForm()
    app.mainloop()
