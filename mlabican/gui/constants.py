from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

# Classificadores disponíveis
CLASSIFIERS = {
    'KNN': KNeighborsClassifier,
    'Naive Bayes': GaussianNB,
    'Decision Tree': DecisionTreeClassifier,
    'Random Forest': RandomForestClassifier,
    'Logistic Regression': LogisticRegression,
    'Neural Network': MLPClassifier,
}

CLASSIFIER_NAMES = list(CLASSIFIERS.keys())


# Dimensões da janela
WINDOW_WIDTH = 650
WINDOW_HEIGHT = 650

# Dimensões dos componentes
ENTRY_WIDTH = 390
ENTRY_HEIGHT = 32
BUTTON_WIDTH = 390
BUTTON_HEIGHT = 36
CHECKBOX_SIZE = 18
EXPORT_BUTTON_WIDTH = 110
EXPORT_BUTTON_HEIGHT = 30

# Dimensões da barra de progresso
PROGRESS_WIDTH = 390
PROGRESS_HEIGHT = 14
PROGRESS_CORNER_RADIUS = 8

# Dimensões da mensagem de status
STATUS_WRAPLENGTH = 450
STATUS_FONT_SIZE = 11

# Espaçamentos gerais
PAD_X_FRAME = 40
PAD_Y_FRAME = 12

# Espaçamentos dos campos
PAD_X_FIELD = 65
PAD_Y_FIELD = (2, 1)

# Espaçamentos das seções
PAD_Y_SECTION = (0, 8)
PAD_Y_TITLE = (12, 2)

# Espaçamentos dos classificadores
PAD_X_CLASSIFIERS = 65
PAD_X_CHECKBOX = (0, 30)
PAD_Y_CLASSIFIER = 3

# Espaçamentos dos botões
PAD_Y_BUTTON = (7, 5)
PAD_X_EXPORT_BUTTON = (10, 0)

# Espaçamentos da barra e mensagem
PAD_Y_PROGRESS = (5, 2)
PAD_Y_STATUS = (0, 5)
