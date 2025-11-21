# Cinematic Navigation - Intelligent Autonomous Video Generation from 3D Gaussian Splatting

## Описание проекта

Система для автоматической генерации кинематографических видео-туров из 3D Gaussian Splatting сцен. Система автономно исследует 3D-сцены, планирует плавные камерные траектории и генерирует профессиональные видео.

## Структура проекта

```
cinematic-navigation/
├── src/                    # Исходный код
│   ├── __init__.py
│   ├── ply_loader.py      # Загрузка и парсинг PLY файлов
│   ├── scene_explorer.py  # Исследование сцены
│   ├── path_planner.py    # Планирование камерных траекторий
│   ├── video_generator.py # Генерация видео
│   └── utils.py           # Вспомогательные функции
├── tests/                  # Тесты
├── data/                   # Входные PLY файлы
├── output/                 # Сгенерированные видео
├── requirements.txt        # Зависимости
└── README.md              # Этот файл
```

## Установка

```bash
pip install -r requirements.txt
```

## Использование

### Базовое использование

```bash
# Панорамный тур (обязательное задание)
python3 src/main.py --input data/ConferenceHall.ply --output output/panorama_tour.mp4 --mode panorama --duration 90

# Панорамный тур с waypoints (>70% покрытие точек)
python3 src/main.py --input data/ConferenceHall.ply --output output/panorama_tour.mp4 --mode panorama --duration 90 --use-waypoints

# Объектный тур (бонусное задание)
python3 src/main.py --input data/ConferenceHall.ply --output output/object_tour.mp4 --mode object --duration 60

# Экспорт пути камеры в JSON для JavaScript рендеринга
python3 src/main.py --input data/ConferenceHall.ply --export-path output/camera_path.json --mode panorama --duration 90 --use-waypoints
```

### Параметры

- `--input`: Путь к PLY файлу (обязательно)
- `--output`: Путь для сохранения видео (по умолчанию: `output/video.mp4`)
- `--mode`: Режим генерации - `panorama` или `object` (по умолчанию: `panorama`)
- `--duration`: Длительность видео в секундах (по умолчанию: 90)
- `--fps`: Кадров в секунду (по умолчанию: 30)
- `--width`: Ширина видео в пикселях (по умолчанию: 1920)
- `--height`: Высота видео в пикселях (по умолчанию: 1080)
- `--use-waypoints`: Использовать waypoints с покрытием >70% точек point cloud
- `--export-path`: Экспортировать путь камеры в JSON для JavaScript рендеринга (three.js)

### Примеры

```bash
# Генерация панорамного тура для всех сцен
for scene in data/*.ply; do
    python3 src/main.py --input "$scene" --output "output/$(basename $scene .ply)_panorama.mp4" --mode panorama --duration 90
done

# Или используйте готовый скрипт
python3 generate_all_videos.py

# Быстрый тест (низкое разрешение, короткое видео)
python3 src/main.py --input data/outdoor-drone.ply --output output/test.mp4 --mode panorama --duration 5 --fps 10 --width 640 --height 480
```

## Основные компоненты

1. **PLY Loader** (`ply_loader.py`) - Загрузка и парсинг PLY файлов Gaussian Splatting
2. **Scene Explorer** (`scene_explorer.py`) - Автономное исследование 3D-сцены, генерация waypoints с покрытием >70%
3. **Path Planner** (`path_planner.py`) - Генерация плавных камерных траекторий, экспорт в JSON
4. **Renderer** (`renderer.py`) - Рендеринг 3D сцен с полным pipeline:
   - Матричные трансформации
   - Проекция через фокальную длину
   - Depth attenuation
   - Z-buffer рендеринг
5. **Video Generator** (`video_generator.py`) - Генерация видео из камерных траекторий

## Особенности

- ✅ Генерация waypoints с покрытием >70% точек point cloud
- ✅ Плавные извилистые траектории через сплайн-интерполяцию
- ✅ Экспорт пути камеры в JSON для JavaScript рендеринга (three.js)
- ✅ Полный pipeline рендеринга:
  - Матричные трансформации (world → camera coordinates)
  - Проекция через фокальную длину
  - Depth attenuation formula для реалистичного затухания
  - Z-buffer для правильного порядка отрисовки
  - OpenCV для отрисовки пикселей
- ✅ Поддержка всех 5 PLY файлов из задания
- ✅ Оптимизированная визуализация с ~336K точек для детальных сцен

## Требования

- Python 3.8+
- PLY файлы в формате Gaussian Splatting

