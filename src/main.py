"""
Главный файл для запуска системы кинематографической навигации
"""

import argparse
import sys
from pathlib import Path

from ply_loader import PLYLoader
from scene_explorer import SceneExplorer
from path_planner import PathPlanner
from video_generator import VideoGenerator


def main():
    parser = argparse.ArgumentParser(
        description='Cinematic Navigation - Генерация видео из 3D Gaussian Splatting сцен'
    )
    parser.add_argument('--input', type=str, required=True,
                       help='Путь к PLY файлу')
    parser.add_argument('--output', type=str, default='output/video.mp4',
                       help='Путь для сохранения видео')
    parser.add_argument('--mode', type=str, choices=['panorama', 'object'], 
                       default='panorama',
                       help='Режим генерации: panorama или object')
    parser.add_argument('--duration', type=float, default=90.0,
                       help='Длительность видео в секундах')
    parser.add_argument('--fps', type=int, default=30,
                       help='Кадров в секунду')
    parser.add_argument('--width', type=int, default=1920,
                       help='Ширина видео')
    parser.add_argument('--height', type=int, default=1080,
                       help='Высота видео')
    parser.add_argument('--export-path', type=str, default=None,
                       help='Экспортировать путь камеры в JSON для JavaScript рендеринга')
    parser.add_argument('--use-waypoints', action='store_true',
                       help='Использовать waypoints с покрытием >70% точек')
    
    args = parser.parse_args()
    
    # Загружаем PLY файл
    print(f"Загрузка PLY файла: {args.input}")
    loader = PLYLoader(args.input)
    try:
        scene_data = loader.load()
        print(f"Сцена загружена успешно")
        print(f"  Chunks: {loader.header['chunk_count']}")
        print(f"  Vertices: {loader.header['vertex_count']}")
    except Exception as e:
        print(f"Ошибка при загрузке PLY файла: {e}")
        sys.exit(1)
    
    # Исследуем сцену
    print("\nИсследование сцены...")
    explorer = SceneExplorer(scene_data)
    bounds = explorer.get_scene_bounds()
    if bounds:
        print(f"Границы сцены:")
        print(f"  Min: {bounds['min']}")
        print(f"  Max: {bounds['max']}")
        print(f"  Center: {bounds['center']}")
        print(f"  Size: {bounds['size']}")
    
    # Планируем путь
    print("\nПланирование камерной траектории...")
    # Увеличиваем smoothness для более плавной траектории (меньше дерганий)
    planner = PathPlanner(explorer, smoothness=1.0)  # Было 0.5, стало 1.0
    
    if args.mode == 'panorama':
        print("Режим: Панорамный тур")
        camera_frames = planner.plan_panorama_tour(
            duration=args.duration, 
            fps=args.fps,
            use_waypoints=args.use_waypoints
        )
    else:
        print("Режим: Объектный тур")
        # Для объектного тура нужны позиции объектов
        # Пока используем ключевые точки сцены
        key_points = explorer.explore_scene(strategy='coverage')
        if len(key_points) >= 3:
            object_positions = key_points[:3]  # Берем первые 3 точки как объекты
        else:
            object_positions = key_points
        camera_frames = planner.plan_object_tour(
            object_positions, duration=args.duration, fps=args.fps
        )
    
    print(f"Создано {len(camera_frames)} кадров камеры")
    
    # Экспорт пути в JSON, если указано
    if args.export_path:
        print(f"\nЭкспорт пути в JSON: {args.export_path}")
        planner.export_path_to_json(camera_frames, args.export_path)
    
    # Генерируем видео
    print("\nГенерация видео...")
    generator = VideoGenerator(
        width=args.width, 
        height=args.height, 
        fps=args.fps,
        scene_data=scene_data
    )
    
    output_path = generator.generate_video(camera_frames, args.output)
    
    print(f"\nГотово! Видео сохранено: {output_path}")


if __name__ == '__main__':
    main()

