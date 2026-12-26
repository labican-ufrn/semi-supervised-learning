# language: pt

Funcionalidade: Exportação de configurações YAML

  Cenário: Exportar configuração pela interface
    Dado que o formulário possui parâmetros válidos
    Quando o usuário solicita a exportação da configuração
    Então a configuração deve ser salva
    E uma mensagem de sucesso deve ser exibida
