# config.py

# Индекс монитора:
# 0 - все мониторы (виртуальный экран)
# 1 - первый монитор
# 2 - второй монитор и т.д.
MONITOR_INDEX = 1

# Область захвата экрана.
# None означает захват всего выбранного монитора.
# Позже можно задать конкретную область.
CAPTURE_REGION = {
    "left": 488,
    "top": 215,
    "width": 656,
    "height": 656
}

# Частота обновления предпросмотра
PREVIEW_FPS = 30

# Размер окна предпросмотра
WINDOW_NAME = "Minesweeper AI - Screen Capture"

# Показывать окно предпросмотра
SHOW_PREVIEW = True

# Начальный размер окна
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 540

# Масштаб
ZOOM_MIN = 0.1
ZOOM_MAX = 5.0
ZOOM_STEP = 1.15