"""
Модуль для исследования и понимания 3D сцены
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN


class SceneExplorer:
    """Класс для автономного исследования 3D сцены"""
    
    def __init__(self, scene_data: Dict):
        """
        Инициализация исследователя сцены
        
        Args:
            scene_data: Данные сцены из PLYLoader
        """
        self.scene_data = scene_data
        self.bounds = scene_data.get('bounds', {})
        self.chunks = scene_data.get('chunks', {})
        self.vertices = scene_data.get('vertices', {})
        
        # Построение пространственной структуры
        self._build_spatial_structure()
        
    def _build_spatial_structure(self):
        """Строит пространственную структуру для навигации"""
        if self.chunks is None:
            return
        
        # Извлекаем центры chunks для построения графа навигации
        bounds = self.chunks['bounds']
        chunk_centers = (bounds[:, :3] + bounds[:, 3:6]) / 2.0
        
        self.chunk_centers = chunk_centers
        self.chunk_tree = KDTree(chunk_centers) if len(chunk_centers) > 0 else None
        
    def explore_scene(self, strategy: str = 'systematic') -> List[np.ndarray]:
        """
        Исследует сцену и возвращает ключевые точки для навигации
        
        Args:
            strategy: Стратегия исследования ('systematic', 'random', 'coverage')
            
        Returns:
            Список ключевых точек (позиций камеры)
        """
        if strategy == 'systematic':
            return self._systematic_exploration()
        elif strategy == 'random':
            return self._random_exploration()
        elif strategy == 'coverage':
            return self._coverage_optimization()
        else:
            return self._systematic_exploration()
    
    def _systematic_exploration(self) -> List[np.ndarray]:
        """Систематическое исследование сцены - камера ВНУТРИ сцены"""
        if self.bounds is None:
            return []
        
        min_bounds = self.bounds['min']
        max_bounds = self.bounds['max']
        center = self.bounds['center']
        size = self.bounds['size']
        
        # Генерируем точки ВНУТРИ сцены (не снаружи!)
        key_points = []
        
        # Используем меньшую сетку, но точки внутри сцены
        grid_size = 4
        
        # Генерируем точки на разных уровнях высоты ВНУТРИ сцены
        z_levels = [
            min_bounds[2] + size[2] * 0.3,  # Нижний уровень
            min_bounds[2] + size[2] * 0.5,  # Средний уровень
            min_bounds[2] + size[2] * 0.7   # Верхний уровень
        ]
        
        for z in z_levels:
            # Создаем сетку точек ВНУТРИ сцены
            for i in range(grid_size):
                for j in range(grid_size):
                    # Используем внутренние точки (не края)
                    x = min_bounds[0] + size[0] * (i + 1) / (grid_size + 1)
                    y = min_bounds[1] + size[1] * (j + 1) / (grid_size + 1)
                    key_points.append(np.array([x, y, z]))
        
        # Добавляем центр и точки около центра
        key_points.append(center)
        
        # Добавляем несколько точек вокруг центра
        offset = size * 0.2  # 20% от размера сцены
        key_points.extend([
            center + np.array([offset[0], 0, 0]),
            center - np.array([offset[0], 0, 0]),
            center + np.array([0, offset[1], 0]),
            center - np.array([0, offset[1], 0]),
            center + np.array([0, 0, offset[2]]),
            center - np.array([0, 0, offset[2]]),
        ])
        
        return key_points
    
    def _random_exploration(self, num_points: int = 20) -> List[np.ndarray]:
        """Случайное исследование сцены"""
        if self.bounds is None:
            return []
        
        min_bounds = self.bounds['min']
        max_bounds = self.bounds['max']
        
        key_points = []
        for _ in range(num_points):
            point = np.array([
                np.random.uniform(min_bounds[0], max_bounds[0]),
                np.random.uniform(min_bounds[1], max_bounds[1]),
                np.random.uniform(min_bounds[2], max_bounds[2])
            ])
            key_points.append(point)
        
        return key_points
    
    def _coverage_optimization(self) -> List[np.ndarray]:
        """Оптимизация покрытия сцены - выбирает точки ВНУТРИ сцены"""
        if self.chunk_centers is None or len(self.chunk_centers) == 0:
            return self._systematic_exploration()
        
        # Фильтруем точки, которые находятся внутри границ сцены
        if self.bounds is None:
            return self._systematic_exploration()
        
        min_bounds = self.bounds['min']
        max_bounds = self.bounds['max']
        
        # Фильтруем chunk centers, которые внутри сцены
        inside_mask = np.all(
            (self.chunk_centers >= min_bounds) & (self.chunk_centers <= max_bounds),
            axis=1
        )
        inside_centers = self.chunk_centers[inside_mask]
        
        if len(inside_centers) == 0:
            return self._systematic_exploration()
        
        # Используем кластеризацию для выбора репрезентативных точек
        if len(inside_centers) > 50:
            # Кластеризация для больших сцен
            # Адаптивный eps на основе размера сцены
            scene_size = np.linalg.norm(max_bounds - min_bounds)
            eps = scene_size * 0.05  # 5% от размера сцены
            
            clustering = DBSCAN(eps=eps, min_samples=5).fit(inside_centers)
            unique_labels = set(clustering.labels_)
            unique_labels.discard(-1)  # Убираем шум
            
            key_points = []
            for label in unique_labels:
                cluster_points = inside_centers[clustering.labels_ == label]
                # Центроид кластера
                centroid = cluster_points.mean(axis=0)
                key_points.append(centroid)
            
            # Если кластеров мало, добавляем больше точек
            if len(key_points) < 10:
                # Добавляем случайные точки из inside_centers
                num_additional = min(20, len(inside_centers))
                indices = np.random.choice(len(inside_centers), num_additional, replace=False)
                key_points.extend(inside_centers[indices])
        else:
            key_points = list(inside_centers)
        
        return key_points
    
    def get_scene_bounds(self) -> Dict:
        """Возвращает границы сцены"""
        return self.bounds
    
    def find_nearby_chunks(self, point: np.ndarray, radius: float = 1.0) -> List[int]:
        """
        Находит chunks в радиусе от точки
        
        Args:
            point: Точка в 3D пространстве
            radius: Радиус поиска
            
        Returns:
            Индексы ближайших chunks
        """
        if self.chunk_tree is None:
            return []
        
        indices = self.chunk_tree.query_ball_point(point, radius)
        return indices if isinstance(indices, list) else [indices]
    
    def estimate_obstacles(self, point: np.ndarray, direction: np.ndarray, 
                          max_distance: float = 5.0) -> float:
        """
        Оценивает наличие препятствий в направлении
        
        Args:
            point: Начальная точка
            direction: Направление движения (нормализованный вектор)
            max_distance: Максимальная дистанция проверки
            
        Returns:
            Расстояние до ближайшего препятствия (или max_distance если препятствий нет)
        """
        if self.chunk_tree is None:
            return max_distance
        
        # Проверяем точки вдоль луча
        num_checks = 20
        step = max_distance / num_checks
        
        for i in range(1, num_checks + 1):
            check_point = point + direction * (step * i)
            nearby = self.find_nearby_chunks(check_point, radius=0.5)
            
            if len(nearby) > 0:
                return step * (i - 1)
        
        return max_distance
    
    def is_point_visible(self, waypoint: np.ndarray, target_point: np.ndarray, 
                        obstacle_threshold: float = 0.3) -> bool:
        """
        Проверяет, видна ли точка из waypoint (прямая линия без препятствий)
        
        Args:
            waypoint: Позиция waypoint
            target_point: Целевая точка для проверки видимости
            obstacle_threshold: Порог для определения препятствия (доля пути)
            
        Returns:
            True если точка видна, False иначе
        """
        if self.chunk_tree is None:
            return True
        
        # Вектор от waypoint к целевой точке
        direction = target_point - waypoint
        distance = np.linalg.norm(direction)
        
        if distance < 1e-6:
            return True
        
        direction = direction / distance
        
        # Оптимизированная проверка: меньше проверок для больших расстояний
        # Используем логарифмическое масштабирование
        num_checks = min(20, max(5, int(distance * 2)))
        step = distance / num_checks
        
        # Проверяем только несколько ключевых точек вдоль пути
        check_indices = np.linspace(0.2, 0.8, num_checks, endpoint=False)
        
        for t in check_indices:
            check_point = waypoint + direction * (distance * t)
            nearby = self.find_nearby_chunks(check_point, radius=obstacle_threshold)
            
            # Если нашли препятствие на пути, точка не видна
            if len(nearby) > 0:
                return False
        
        return True
    
    def get_visible_points_ratio(self, waypoint: np.ndarray, 
                                 points: np.ndarray,
                                 obstacle_threshold: float = 0.3,
                                 sample_size: Optional[int] = None) -> float:
        """
        Вычисляет долю видимых точек из waypoint
        
        Args:
            waypoint: Позиция waypoint
            points: Массив точек для проверки
            obstacle_threshold: Порог для определения препятствия
            sample_size: Если указан, проверяет только выборку точек (для ускорения)
            
        Returns:
            Доля видимых точек (0-1)
        """
        if len(points) == 0:
            return 0.0
        
        # Для больших массивов используем выборку
        if sample_size is not None and len(points) > sample_size:
            indices = np.random.choice(len(points), sample_size, replace=False)
            points_to_check = points[indices]
        else:
            points_to_check = points
        
        visible_count = 0
        for point in points_to_check:
            if self.is_point_visible(waypoint, point, obstacle_threshold):
                visible_count += 1
        
        return visible_count / len(points_to_check)
    
    def generate_waypoints_with_coverage(self, min_coverage: float = 0.7,
                                        num_candidates: int = 100,
                                        num_waypoints: int = 10) -> List[np.ndarray]:
        """
        Генерирует waypoints, от которых видно >70% точек point cloud
        
        Args:
            min_coverage: Минимальная доля видимых точек (по умолчанию 0.7 = 70%)
            num_candidates: Количество кандидатов для проверки
            num_waypoints: Количество waypoints для генерации
            
        Returns:
            Список waypoints, удовлетворяющих условию
        """
        if self.chunk_centers is None or len(self.chunk_centers) == 0:
            return self._systematic_exploration()
        
        # Используем chunk centers как точки для проверки видимости
        points_to_check = self.chunk_centers
        
        # Генерируем кандидатов на waypoints
        if self.bounds is None:
            return []
        
        min_bounds = self.bounds['min']
        max_bounds = self.bounds['max']
        
        # Генерируем случайные кандидаты
        candidates = []
        for _ in range(num_candidates):
            candidate = np.array([
                np.random.uniform(min_bounds[0], max_bounds[0]),
                np.random.uniform(min_bounds[1], max_bounds[1]),
                np.random.uniform(min_bounds[2], max_bounds[2])
            ])
            candidates.append(candidate)
        
        # Проверяем каждый кандидат на покрытие
        # Используем выборку для ускорения (проверяем 1000 случайных точек вместо всех)
        sample_size = min(1000, len(points_to_check))
        
        valid_waypoints = []
        for i, candidate in enumerate(candidates):
            if i % 10 == 0:
                print(f"   Проверка кандидата {i+1}/{len(candidates)}...", end='\r')
            coverage = self.get_visible_points_ratio(
                candidate, points_to_check, 
                sample_size=sample_size
            )
            if coverage >= min_coverage:
                valid_waypoints.append((candidate, coverage))
        
        if len(candidates) > 0:
            print()  # Новая строка после прогресса
        
        # Сортируем по покрытию (лучшие первыми)
        valid_waypoints.sort(key=lambda x: x[1], reverse=True)
        
        # Выбираем лучшие waypoints, стараясь чтобы они были распределены в пространстве
        selected_waypoints = []
        min_distance_between = np.linalg.norm(max_bounds - min_bounds) * 0.1
        
        for waypoint, coverage in valid_waypoints:
            # Проверяем, не слишком ли близко к уже выбранным
            too_close = False
            for selected in selected_waypoints:
                if np.linalg.norm(waypoint - selected) < min_distance_between:
                    too_close = True
                    break
            
            if not too_close:
                selected_waypoints.append(waypoint)
                if len(selected_waypoints) >= num_waypoints:
                    break
        
        # Если не нашли достаточно waypoints, добавляем лучшие из оставшихся
        if len(selected_waypoints) < num_waypoints:
            for waypoint, _ in valid_waypoints:
                if waypoint not in selected_waypoints:
                    selected_waypoints.append(waypoint)
                    if len(selected_waypoints) >= num_waypoints:
                        break
        
        # Если все еще недостаточно, используем fallback
        if len(selected_waypoints) < 2:
            return self._coverage_optimization()
        
        return selected_waypoints

