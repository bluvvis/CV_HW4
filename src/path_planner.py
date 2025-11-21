"""
Модуль для планирования плавных камерных траекторий
"""

import numpy as np
import json
from typing import List, Tuple, Optional, Dict
from scipy.interpolate import splprep, splev
from scipy.spatial.distance import euclidean
from scipy.ndimage import gaussian_filter1d
from pathlib import Path


class PathPlanner:
    """Класс для планирования камерных траекторий"""
    
    def __init__(self, scene_explorer, smoothness: float = 0.5):
        """
        Инициализация планировщика пути
        
        Args:
            scene_explorer: Экземпляр SceneExplorer
            smoothness: Параметр плавности (0-1)
        """
        self.scene_explorer = scene_explorer
        self.smoothness = smoothness
        
    def plan_panorama_tour(self, duration: float = 90.0, fps: int = 30, 
                          use_waypoints: bool = True) -> List[Dict]:
        """
        Планирует панорамный тур 360° по сцене
        
        Args:
            duration: Длительность видео в секундах
            fps: Кадров в секунду
            use_waypoints: Использовать waypoints с покрытием >70% точек
            
        Returns:
            Список кадров с позицией и ориентацией камеры
        """
        if use_waypoints:
            # Используем новый метод генерации waypoints с покрытием >70%
            try:
                key_points = self.scene_explorer.generate_waypoints_with_coverage(
                    min_coverage=0.7,
                    num_candidates=200,
                    num_waypoints=15
                )
            except Exception as e:
                print(f"Предупреждение: не удалось сгенерировать waypoints: {e}")
                key_points = self.scene_explorer.explore_scene(strategy='coverage')
        else:
            key_points = self.scene_explorer.explore_scene(strategy='coverage')
        
        if len(key_points) < 2:
            # Fallback на систематическое исследование
            key_points = self.scene_explorer.explore_scene(strategy='systematic')
        
        # Создаем плавную траекторию через ключевые точки (извилистая линия)
        trajectory = self._create_smooth_trajectory(key_points, duration, fps)
        
        # Улучшаем траекторию - убеждаемся, что камера находится внутри или близко к сцене
        bounds = self.scene_explorer.get_scene_bounds()
        if bounds:
            scene_center = bounds['center']
            scene_size = bounds['size']
            scene_size_norm = np.linalg.norm(scene_size)
            
            # Корректируем траекторию, чтобы камера была ближе к сцене и всегда смотрела на неё
            for i, pos in enumerate(trajectory):
                # Если точка слишком далеко от сцены, приближаем её
                dist_to_center = np.linalg.norm(pos - scene_center)
                # Оптимальное расстояние - 35-45% от размера сцены для лучшего обзора
                # Ближе к сцене, чтобы видеть больше деталей
                optimal_distance = scene_size_norm * 0.4  # Ближе к сцене
                max_distance = scene_size_norm * 0.55  # Максимум
                min_distance = scene_size_norm * 0.25  # Минимум
                
                if dist_to_center > max_distance:
                    # Приближаем точку к центру сцены
                    direction = (pos - scene_center) / (dist_to_center + 1e-6)
                    trajectory[i] = scene_center + direction * optimal_distance
                elif dist_to_center < min_distance:
                    # Отодвигаем точку от центра
                    direction = (pos - scene_center) / (dist_to_center + 1e-6)
                    trajectory[i] = scene_center + direction * optimal_distance
                
                # Также убеждаемся, что точка не слишком близко к границам
                min_bounds = bounds['min']
                max_bounds = bounds['max']
                # Расширяем границы на 10% для камеры
                margin = scene_size * 0.1
                trajectory[i] = np.clip(trajectory[i], min_bounds - margin, max_bounds + margin)
        
        # Применяем обход препятствий
        trajectory = self.avoid_obstacles(trajectory)
        
        # Валидация траектории
        trajectory = self._validate_trajectory(trajectory)
        
        # Добавляем ориентацию камеры (look-at точки)
        camera_frames = []
        bounds = self.scene_explorer.get_scene_bounds()
        scene_center = bounds['center'] if bounds else np.array([0, 0, 0])
        
        # Предварительно вычисляем все направления для плавности
        scene_size_norm = np.linalg.norm(bounds['size'])
        forward_vectors = []
        
        for i, pos in enumerate(trajectory):
            # ВСЕГДА смотрим на центр сцены - это гарантирует, что камера видит сцену
            direction_to_center = scene_center - pos
            dist_to_center = np.linalg.norm(direction_to_center)
            
            # Всегда используем центр сцены как look_at
            look_at = scene_center
            
            # Вычисляем направление к центру
            forward = look_at - pos
            forward_norm = np.linalg.norm(forward)
            
            if forward_norm < 1e-6:
                # Если позиция совпадает с центром, используем направление движения
                if i > 0:
                    forward = pos - trajectory[i-1]
                elif i < len(trajectory) - 1:
                    forward = trajectory[i+1] - pos
                else:
                    forward = np.array([1, 0, 0])  # Fallback
                forward_norm = np.linalg.norm(forward)
            
            if forward_norm > 1e-6:
                forward = forward / forward_norm
            else:
                forward = np.array([1, 0, 0])
            
            forward_vectors.append(forward)
        
        # Применяем сглаживание к направлениям для устранения дерганий
        if len(forward_vectors) > 3:
            forward_array = np.array(forward_vectors)
            # Сглаживаем каждую компоненту отдельно
            forward_array[:, 0] = gaussian_filter1d(forward_array[:, 0], sigma=2.0)
            forward_array[:, 1] = gaussian_filter1d(forward_array[:, 1], sigma=2.0)
            forward_array[:, 2] = gaussian_filter1d(forward_array[:, 2], sigma=2.0)
            # Нормализуем после сглаживания
            norms = np.linalg.norm(forward_array, axis=1, keepdims=True)
            forward_vectors = (forward_array / (norms + 1e-6))
        
        # Теперь создаем кадры с уже сглаженными направлениями
        for i, pos in enumerate(trajectory):
            look_at = scene_center
            forward = forward_vectors[i] if isinstance(forward_vectors, np.ndarray) else np.array(forward_vectors[i])
            
            # Forward уже вычислен и сглажен выше
            
            # Вектор "вверх" (обычно Z, но корректируем если нужно)
            up_world = np.array([0, 0, 1])
            
            # Правый вектор
            right = np.cross(forward, up_world)
            right_norm = np.linalg.norm(right)
            if right_norm < 1e-6:
                # Если forward параллелен up, используем другой up
                up_world = np.array([0, 1, 0])
                right = np.cross(forward, up_world)
                right_norm = np.linalg.norm(right)
            right = right / (right_norm + 1e-6)
            
            # Корректируем up для ортогональности
            up = np.cross(right, forward)
            up = up / (np.linalg.norm(up) + 1e-6)
            
            camera_frames.append({
                'position': pos,
                'forward': forward,
                'up': up,
                'right': right,
                'frame': i,
                'look_at': look_at
            })
        
        return camera_frames
    
    def plan_object_tour(self, object_positions: List[np.ndarray], 
                        duration: float = 60.0, fps: int = 30) -> List[Dict]:
        """
        Планирует тур между объектами
        
        Args:
            object_positions: Позиции объектов для посещения
            duration: Длительность видео в секундах
            fps: Кадров в секунду
            
        Returns:
            Список кадров с позицией и ориентацией камеры
        """
        if len(object_positions) < 2:
            return []
        
        # Создаем траекторию между объектами
        trajectory = self._create_smooth_trajectory(object_positions, duration, fps)
        
        camera_frames = []
        for i, pos in enumerate(trajectory):
            # Находим ближайший объект
            nearest_obj_idx = min(range(len(object_positions)),
                                key=lambda j: euclidean(pos, object_positions[j]))
            look_at = object_positions[nearest_obj_idx]
            
            # Вычисляем ориентацию камеры
            forward = look_at - pos
            forward = forward / (np.linalg.norm(forward) + 1e-6)
            
            up = np.array([0, 0, 1])
            right = np.cross(forward, up)
            right = right / (np.linalg.norm(right) + 1e-6)
            up = np.cross(right, forward)
            
            camera_frames.append({
                'position': pos,
                'forward': forward,
                'up': up,
                'right': right,
                'frame': i,
                'target_object': nearest_obj_idx
            })
        
        return camera_frames
    
    def _create_smooth_trajectory(self, key_points: List[np.ndarray], 
                                 duration: float, fps: int) -> List[np.ndarray]:
        """
        Создает плавную траекторию через ключевые точки
        
        Args:
            key_points: Ключевые точки маршрута
            duration: Длительность в секундах
            fps: Кадров в секунду
            
        Returns:
            Список позиций камеры для каждого кадра
        """
        if len(key_points) < 2:
            return key_points
        
        num_frames = int(duration * fps)
        
        # Преобразуем в массив
        points = np.array(key_points)
        
        # Используем сплайн-интерполяцию для плавности
        try:
            # Увеличиваем smoothness для более плавной траектории
            # s - параметр сглаживания (больше = плавнее, но дальше от исходных точек)
            smoothness_param = self.smoothness * len(key_points) * 3.0  # Увеличили в 3 раза для большей плавности
            
            # Параметризация по длине пути
            # k - степень сплайна (3 = кубический, максимальная плавность)
            k = min(3, len(key_points)-1)
            if k < 3 and len(key_points) >= 4:
                # Если точек достаточно, используем кубический сплайн
                k = 3
            
            tck, u = splprep([points[:, 0], points[:, 1], points[:, 2]], 
                           s=smoothness_param, k=k)
            
            # Генерируем равномерно распределенные точки
            u_new = np.linspace(0, 1, num_frames)
            trajectory = splev(u_new, tck)
            trajectory = np.array(trajectory).T
            
            # Дополнительное сглаживание: применяем фильтр для устранения резких движений
            if len(trajectory) > 3:
                # Более сильное сглаживание для устранения дерганий
                trajectory[:, 0] = gaussian_filter1d(trajectory[:, 0], sigma=2.0)  # Увеличили с 1.0 до 2.0
                trajectory[:, 1] = gaussian_filter1d(trajectory[:, 1], sigma=2.0)
                trajectory[:, 2] = gaussian_filter1d(trajectory[:, 2], sigma=2.0)
            
        except Exception as e:
            # Fallback на линейную интерполяцию с дополнительным сглаживанием
            trajectory = self._linear_interpolation(key_points, num_frames)
            # Применяем сглаживание даже к линейной интерполяции
            if len(trajectory) > 3:
                trajectory[:, 0] = gaussian_filter1d(trajectory[:, 0], sigma=2.0)
                trajectory[:, 1] = gaussian_filter1d(trajectory[:, 1], sigma=2.0)
                trajectory[:, 2] = gaussian_filter1d(trajectory[:, 2], sigma=2.0)
        
        return trajectory
    
    def _linear_interpolation(self, key_points: List[np.ndarray], 
                            num_frames: int) -> List[np.ndarray]:
        """Линейная интерполяция между точками"""
        if len(key_points) < 2:
            return key_points
        
        trajectory = []
        total_segments = len(key_points) - 1
        frames_per_segment = num_frames // total_segments
        
        for i in range(total_segments):
            start = key_points[i]
            end = key_points[i + 1]
            
            for j in range(frames_per_segment):
                t = j / frames_per_segment
                point = start + t * (end - start)
                trajectory.append(point)
        
        # Добавляем последнюю точку
        trajectory.append(key_points[-1])
        
        return trajectory
    
    def avoid_obstacles(self, trajectory: List[np.ndarray]) -> List[np.ndarray]:
        """
        Корректирует траекторию для обхода препятствий (улучшенная версия)
        
        Args:
            trajectory: Исходная траектория
            
        Returns:
            Скорректированная траектория
        """
        if len(trajectory) < 2:
            return trajectory
        
        corrected = [trajectory[0]]  # Первая точка без изменений
        
        for i in range(1, len(trajectory)):
            pos = trajectory[i]
            prev_pos = corrected[-1]
            
            # Направление движения
            direction = pos - prev_pos
            distance = np.linalg.norm(direction)
            
            if distance < 1e-6:
                corrected.append(pos)
                continue
            
            direction = direction / distance
            
            # Проверяем препятствия вдоль пути
            # Используем несколько проверок для более точного обнаружения
            num_checks = 5
            min_obstacle_distance = float('inf')
            
            for j in range(num_checks):
                check_pos = prev_pos + direction * (distance * j / num_checks)
                obstacle_distance = self.scene_explorer.estimate_obstacles(
                    check_pos, direction, max_distance=distance / num_checks * 2
                )
                min_obstacle_distance = min(min_obstacle_distance, obstacle_distance)
            
            # Если препятствие слишком близко, корректируем траекторию
            if min_obstacle_distance < distance * 0.3:
                # Находим перпендикулярное направление для обхода
                up = np.array([0, 0, 1])
                perpendicular = np.cross(direction, up)
                perpendicular_norm = np.linalg.norm(perpendicular)
                
                if perpendicular_norm > 1e-6:
                    perpendicular = perpendicular / perpendicular_norm
                else:
                    # Если direction параллелен up, используем другой вектор
                    right = np.array([1, 0, 0])
                    perpendicular = np.cross(direction, right)
                    perpendicular = perpendicular / (np.linalg.norm(perpendicular) + 1e-6)
                
                # Смещаем траекторию в сторону
                offset_distance = min_obstacle_distance * 0.5
                corrected_pos = pos + perpendicular * offset_distance
                corrected.append(corrected_pos)
            else:
                corrected.append(pos)
        
        return corrected
    
    def _validate_trajectory(self, trajectory: List[np.ndarray]) -> List[np.ndarray]:
        """
        Валидирует траекторию - проверяет, что все точки валидны
        
        Args:
            trajectory: Траектория для валидации
            
        Returns:
            Валидированная траектория
        """
        if len(trajectory) == 0:
            return trajectory
        
        bounds = self.scene_explorer.get_scene_bounds()
        if bounds is None:
            return trajectory
        
        validated = []
        min_bounds = bounds['min']
        max_bounds = bounds['max']
        scene_center = bounds['center']
        scene_size = bounds['size']
        scene_size_norm = np.linalg.norm(scene_size)
        
        for pos in trajectory:
            # Проверяем, что точка не слишком далеко от сцены
            dist_to_center = np.linalg.norm(pos - scene_center)
            max_distance = scene_size_norm * 0.8  # Максимум 80% от размера
            
            if dist_to_center > max_distance:
                # Приближаем к центру
                direction = (pos - scene_center) / (dist_to_center + 1e-6)
                pos = scene_center + direction * max_distance
            
            # Проверяем, что точка не слишком близко к препятствиям
            nearby_chunks = self.scene_explorer.find_nearby_chunks(pos, radius=0.5)
            if len(nearby_chunks) > 10:  # Слишком много chunks рядом
                # Отодвигаем точку
                # Находим направление от ближайших chunks
                if self.scene_explorer.chunk_centers is not None and len(nearby_chunks) > 0:
                    nearby_centers = self.scene_explorer.chunk_centers[nearby_chunks]
                    avg_nearby = nearby_centers.mean(axis=0)
                    away_direction = (pos - avg_nearby) / (np.linalg.norm(pos - avg_nearby) + 1e-6)
                    pos = pos + away_direction * 0.3
            
            validated.append(pos)
        
        return validated
    
    def export_path_to_json(self, camera_frames: List[Dict], output_path: str) -> str:
        """
        Экспортирует путь камеры в JSON формат для рендеринга в JavaScript (three.js)
        
        Args:
            camera_frames: Список кадров с позицией и ориентацией камеры
            output_path: Путь для сохранения JSON файла
            
        Returns:
            Путь к созданному JSON файлу
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Подготавливаем данные для экспорта
        path_data = {
            'frames': [],
            'metadata': {
                'total_frames': len(camera_frames),
                'format': 'three.js camera path'
            }
        }
        
        for frame in camera_frames:
            frame_data = {
                'position': {
                    'x': float(frame['position'][0]),
                    'y': float(frame['position'][1]),
                    'z': float(frame['position'][2])
                },
                'forward': {
                    'x': float(frame['forward'][0]),
                    'y': float(frame['forward'][1]),
                    'z': float(frame['forward'][2])
                },
                'up': {
                    'x': float(frame['up'][0]),
                    'y': float(frame['up'][1]),
                    'z': float(frame['up'][2])
                },
                'right': {
                    'x': float(frame['right'][0]),
                    'y': float(frame['right'][1]),
                    'z': float(frame['right'][2])
                }
            }
            
            if 'frame' in frame:
                frame_data['frame'] = int(frame['frame'])
            
            path_data['frames'].append(frame_data)
        
        # Сохраняем в JSON
        with open(output_path, 'w') as f:
            json.dump(path_data, f, indent=2)
        
        print(f"Путь экспортирован в: {output_path}")
        return str(output_path)

