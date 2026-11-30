# src/cell_classifier/cell_labels.py

CELL_LABELS = {
    "closed": "Закрыта",
    "empty": "Пустая",
    "1": "Число 1",
    "2": "Число 2",
    "3": "Число 3",
    "4": "Число 4",
    "5": "Число 5",
    "6": "Число 6",
    "7": "Число 7",
    "8": "Число 8",
    "flag": "Флаг",
    "mine": "Мина",
    "exploded": "Взорванная мина",
    "wrong_flag": "Ошибочный флаг",
    "question": "Вопрос",
    "unknown": "Неизвестно"
}

CELL_CLASSES = tuple(CELL_LABELS.keys())