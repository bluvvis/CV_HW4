#!/usr/bin/env python3
"""
Скрипт для проверки качества видео и создания тестового кадра
"""

import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, 'src')
from ply_loader import PLYLoader
from scene_explorer import SceneExplorer
from path_planner import PathPlanner
from video_generator import VideoGenerator

def check_video_quality():
    """Проверяет качество видео и создает тестовый кадр"""
    
    print("=" * 70)
    print("ПРОВЕРКА КАЧЕСТВА ВИДЕО OUTDOOR-DRONE")
    print("=" * 70)
    
    # Загружаем сцену
    print("\n1. Загрузка сцены...")
    loader = PLYLoader('data/outdoor-drone.ply')
    scene_data = loader.load()
    print(f"   ✓ Chunks: {loader.header['chunk_count']}")
    print(f"   ✓ Vertices: {loader.header['vertex_count']}")
    
    # Создаем explorer и planner
    print("\n2. Создание explorer и planner...")
    explorer = SceneExplorer(scene_data)
    planner = PathPlanner(explorer, smoothness=0.5)
    
    # Генерируем траекторию
    print("\n3. Генерация траектории...")
    camera_frames = planner.plan_panorama_tour(duration=5, fps=10, use_waypoints=False)
    print(f"   ✓ Создано {len(camera_frames)} кадров")
    
    # Создаем генератор
    print("\n4. Создание рендерера...")
    generator = VideoGenerator(width=1920, height=1080, fps=30, scene_data=scene_data)
    
    if generator.renderer is None:
        print("   ✗ Рендерер не создан!")
        return
    
    renderer = generator.renderer
    print(f"   ✓ Рендерер создан")
    print(f"   ✓ Точки в point cloud: {len(renderer.point_cloud['points'])}")
    print(f"   ✓ FOV: {renderer.fov}°")
    print(f"   ✓ Near: {renderer.near}, Far: {renderer.far}")
    
    # Рендерим несколько тестовых кадров
    print("\n5. Рендеринг тестовых кадров...")
    output_dir = Path('output/debug')
    output_dir.mkdir(exist_ok=True)
    
    test_indices = [0, len(camera_frames)//4, len(camera_frames)//2, len(camera_frames)*3//4, len(camera_frames)-1]
    
    for i in test_indices:
        frame_data = camera_frames[i]
        print(f"\n   Кадр {i}:")
        print(f"     Позиция: {frame_data['position']}")
        print(f"     Forward: {frame_data['forward']}")
        
        # Рендерим кадр
        frame = renderer.render_frame(
            frame_data['position'],
            frame_data['forward'],
            frame_data['up']
        )
        
        # Сохраняем
        output_path = output_dir / f"test_frame_{i:04d}.png"
        cv2.imwrite(str(output_path), frame)
        
        # Статистика кадра
        non_zero = np.count_nonzero(frame)
        total_pixels = frame.shape[0] * frame.shape[1] * frame.shape[2]
        fill_rate = non_zero / total_pixels * 100
        
        # Проверяем яркость
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = gray.mean()
        
        print(f"     ✓ Сохранено: {output_path}")
        print(f"     Заполненность: {fill_rate:.2f}%")
        print(f"     Средняя яркость: {avg_brightness:.1f}/255")
        
        # Проверяем, есть ли видимые детали
        unique_colors = len(np.unique(frame.reshape(-1, 3), axis=0))
        print(f"     Уникальных цветов: {unique_colors}")
    
    print("\n" + "=" * 70)
    print("Проверка завершена! Проверьте кадры в output/debug/")
    print("=" * 70)
    print("\nЧТО ДОЛЖНО БЫТЬ ВИДНО:")
    print("- 3D сцена outdoor-drone как point cloud (цветные точки)")
    print("- Плавное движение камеры вокруг сцены")
    print("- Детали ландшафта, зданий, объектов (в зависимости от сцены)")
    print("- Depth attenuation (дальние объекты темнее и меньше)")
    print("- Плавные переходы между кадрами")

if __name__ == '__main__':
    check_video_quality()


