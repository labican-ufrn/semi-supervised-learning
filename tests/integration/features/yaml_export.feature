# language: pt

Funcionalidade: Exportação de configurações YAML

  Cenário: Exportar configuração pela interface
    Dado que o formulário possui parâmetros válidos
    Quando o usuário solicita a exportação da configuração
    Então a configuração deve ser salva
    E uma mensagem de sucesso deve ser exibida


  Cenário: Não exportar configuração com parâmetros inválidos
    Dado que o formulário possui parâmetros inválidos
    Quando o usuário solicita a exportação da configuração
    Então a janela de salvamento não deve ser aberta


  Cenário: Cancelar a exportação da configuração
    Dado que o formulário possui parâmetros válidos
    Quando o usuário cancela a exportação
    Então nenhum arquivo deve ser salvo


  Cenário: Tratar erro de permissão ao salvar
    Dado que o formulário possui parâmetros válidos
    Quando ocorre um erro de permissão ao salvar o arquivo
    Então a mensagem de erro de permissão deve ser exibida


  Cenário: Tratar erro inesperado durante a exportação
    Dado que o formulário possui parâmetros válidos
    Quando ocorre um erro inesperado durante a exportação
    Então a mensagem de erro inesperado deve ser exibida
