"""
Модуль для рендеринга 3D сцен
"""

import numpy as np
import cv2
from typing import Dict, List, Optional, Tuple

# Попытка импортировать Open3D (опционально)
try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


class SceneRenderer:
    """Класс для рендеринга 3D сцен"""
    
    def __init__(self, scene_data: Dict, width: int = 1920, height: int = 1080,
                 use_chunk_corners: bool = True, points_per_chunk: int = 8):
        """
        Инициализация рендерера
        
        Args:
            scene_data: Данные сцены из PLYLoader
            width: Ширина изображения
            height: Высота изображения
            use_chunk_corners: Использовать углы chunks для более детальной визуализации
            points_per_chunk: Количество точек на chunk (8 для углов, 27 для сетки 3x3x3)
        """
        self.scene_data = scene_data
        self.width = width
        self.height = height
        
        # Создаем point cloud из chunks
        self.point_cloud = self._create_point_cloud(
            use_chunk_corners=use_chunk_corners,
            points_per_chunk=points_per_chunk
        )
        
        # Настройки камеры
        self.fov = 110.0  # Увеличили FOV для лучшего обзора (было 90)
        self.near = 0.1
        # Автоматически определяем дальность на основе размера сцены
        if scene_data.get('bounds'):
            bounds = scene_data['bounds']
            scene_size = np.linalg.norm(bounds['size'])
            self.far = scene_size * 6.0  # В 6 раз больше размера сцены - чтобы видеть дальние объекты
        else:
            self.far = 2000.0
        
    def _create_point_cloud(self, use_chunk_corners: bool = True, 
                           points_per_chunk: int = 8) -> Optional[Dict]:
        """
        Создает point cloud из chunks (возвращает словарь с точками и цветами)
        
        Args:
            use_chunk_corners: Если True, создает точки из углов bounding box'ов chunks
            points_per_chunk: Количество точек на chunk (если use_chunk_corners=True)
        """
        if self.scene_data.get('chunks') is None:
            return None
        
        chunks = self.scene_data['chunks']
        bounds = chunks['bounds']
        
        if use_chunk_corners:
            # Создаем точки из углов bounding box'ов для более детальной визуализации
            all_points = []
            all_colors = []
            
            colors = chunks.get('colors', None)
            
            for i in range(len(bounds)):
                min_bounds = bounds[i, :3]
                max_bounds = bounds[i, 3:6]
                
                # Создаем точки на углах и внутри bounding box
                if points_per_chunk == 8:
                    # 8 углов куба
                    corners = np.array([
                        [min_bounds[0], min_bounds[1], min_bounds[2]],
                        [max_bounds[0], min_bounds[1], min_bounds[2]],
                        [min_bounds[0], max_bounds[1], min_bounds[2]],
                        [max_bounds[0], max_bounds[1], min_bounds[2]],
                        [min_bounds[0], min_bounds[1], max_bounds[2]],
                        [max_bounds[0], min_bounds[1], max_bounds[2]],
                        [min_bounds[0], max_bounds[1], max_bounds[2]],
                        [max_bounds[0], max_bounds[1], max_bounds[2]],
                    ])
                elif points_per_chunk == 27:
                    # 27 точек (3x3x3 сетка внутри куба)
                    x_coords = np.linspace(min_bounds[0], max_bounds[0], 3)
                    y_coords = np.linspace(min_bounds[1], max_bounds[1], 3)
                    z_coords = np.linspace(min_bounds[2], max_bounds[2], 3)
                    xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords)
                    corners = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
                elif points_per_chunk == 64:
                    # 64 точки (4x4x4 сетка) для более детальной визуализации
                    x_coords = np.linspace(min_bounds[0], max_bounds[0], 4)
                    y_coords = np.linspace(min_bounds[1], max_bounds[1], 4)
                    z_coords = np.linspace(min_bounds[2], max_bounds[2], 4)
                    xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords)
                    corners = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
                elif points_per_chunk == 125:
                    # 125 точек (5x5x5 сетка)
                    x_coords = np.linspace(min_bounds[0], max_bounds[0], 5)
                    y_coords = np.linspace(min_bounds[1], max_bounds[1], 5)
                    z_coords = np.linspace(min_bounds[2], max_bounds[2], 5)
                    xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords)
                    corners = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
                elif points_per_chunk == 216:
                    # 216 точек (6x6x6 сетка)
                    x_coords = np.linspace(min_bounds[0], max_bounds[0], 6)
                    y_coords = np.linspace(min_bounds[1], max_bounds[1], 6)
                    z_coords = np.linspace(min_bounds[2], max_bounds[2], 6)
                    xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords)
                    corners = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
                else:
                    # По умолчанию - центр
                    corners = np.array([(min_bounds + max_bounds) / 2.0])
                
                all_points.append(corners)
                
                # Цвета для точек
                if colors is not None:
                    # Интерполируем цвет между min и max для каждой точки
                    min_color = colors[i, :3]
                    max_color = colors[i, 3:6]
                    
                    if points_per_chunk == 8:
                        # Для углов используем разные цвета (интерполяция)
                        chunk_colors = np.tile((min_color + max_color) / 2.0, (len(corners), 1))
                    else:
                        # Для сетки создаем градиент цветов
                        chunk_colors = []
                        for corner in corners:
                            # Нормализуем позицию угла относительно bounding box
                            t = (corner - min_bounds) / (max_bounds - min_bounds + 1e-6)
                            t = np.clip(t, 0, 1)
                            # Интерполируем цвет
                            color = min_color + t * (max_color - min_color)
                            chunk_colors.append(color)
                        chunk_colors = np.array(chunk_colors)
                    
                    chunk_colors = np.clip(chunk_colors, 0, 1)
                else:
                    # Используем цвет на основе позиции для визуализации
                    center = (min_bounds + max_bounds) / 2.0
                    # Простой цветовой градиент на основе Z координаты
                    normalized_z = (center[2] - bounds[:, 2].min()) / (bounds[:, 2].max() - bounds[:, 2].min() + 1e-6)
                    base_color = np.array([0.2, 0.5, 0.8]) * normalized_z + np.array([0.1, 0.3, 0.6]) * (1 - normalized_z)
                    chunk_colors = np.tile(base_color, (len(corners), 1))
                
                all_colors.append(chunk_colors)
            
            points = np.vstack(all_points)
            colors_array = np.vstack(all_colors)
        else:
            # Просто центры chunks (старый метод)
            points = (bounds[:, :3] + bounds[:, 3:6]) / 2.0
            
            colors = chunks.get('colors', None)
            if colors is not None:
                colors_array = (colors[:, :3] + colors[:, 3:6]) / 2.0
                colors_array = np.clip(colors_array, 0, 1)
            else:
                # Используем цвет на основе позиции для визуализации
                bounds_all = scene_data.get('bounds', {})
                if bounds_all and 'min' in bounds_all:
                    min_bounds = bounds_all['min']
                    max_bounds = bounds_all['max']
                    normalized_z = (points[:, 2] - min_bounds[2]) / (max_bounds[2] - min_bounds[2] + 1e-6)
                    colors_array = np.column_stack([
                        normalized_z * 0.8 + 0.2,
                        normalized_z * 0.6 + 0.3,
                        normalized_z * 0.4 + 0.4
                    ])
                else:
                    colors_array = np.ones((len(points), 3)) * 0.7
        
        # Возвращаем словарь вместо Open3D point cloud
        return {
            'points': points,
            'colors': colors_array
        }
    
    def render_frame(self, camera_position: np.ndarray, 
                    camera_forward: np.ndarray,
                    camera_up: np.ndarray) -> np.ndarray:
        """
        Рендерит кадр с заданной позицией камеры
        
        Args:
            camera_position: Позиция камеры [x, y, z]
            camera_forward: Вектор направления камеры (нормализованный)
            camera_up: Вектор "вверх" камеры (нормализованный)
            
        Returns:
            Изображение кадра (numpy array, BGR формат)
        """
        if self.point_cloud is None:
            # Возвращаем черный кадр, если нет данных
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Используем простую проекцию точек (быстрее, чем Open3D визуализатор)
        return self._render_simple_projection(camera_position, camera_forward, camera_up)
    
    def _render_simple_projection(self, camera_position: np.ndarray,
                                  camera_forward: np.ndarray,
                                  camera_up: np.ndarray) -> np.ndarray:
        """
        Рендерит кадр используя матричные трансформации и проекцию через фокальную длину
        с depth attenuation (затухание по глубине)
        
        Args:
            camera_position: Позиция камеры
            camera_forward: Вектор направления камеры
            camera_up: Вектор "вверх" камеры
            
        Returns:
            Изображение кадра
        """
        # Создаем черное изображение
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Получаем точки и цвета (numpy массивы)
        points = self.point_cloud['points']  # Shape: (N, 3)
        colors = self.point_cloud['colors']  # Shape: (N, 3)
        
        if len(points) == 0:
            return image
        
        # ===== МАТРИЧНЫЕ ТРАНСФОРМАЦИИ =====
        # 1. Создаем матрицу преобразования в систему координат камеры
        forward = camera_forward / (np.linalg.norm(camera_forward) + 1e-6)
        camera_up_norm = camera_up / (np.linalg.norm(camera_up) + 1e-6)
        
        # Правильный порядок: right = forward x up, затем up = right x forward
        right = np.cross(forward, camera_up_norm)
        right_norm = np.linalg.norm(right)
        if right_norm < 1e-6:
            # Если forward и up параллельны, используем другой up
            if abs(forward[2]) < 0.9:
                camera_up_norm = np.array([0, 0, 1])
            else:
                camera_up_norm = np.array([0, 1, 0])
            right = np.cross(forward, camera_up_norm)
            right_norm = np.linalg.norm(right)
        right = right / (right_norm + 1e-6)
        
        # Пересчитываем up для ортогональности
        up = np.cross(right, forward)
        up = up / (np.linalg.norm(up) + 1e-6)
        
        # Матрица поворота камеры (world to camera)
        # В системе координат камеры OpenGL/CV: x - вправо, y - вверх, z - назад (от камеры)
        # Поэтому используем -forward для z компоненты
        R_cam = np.array([right, up, -forward])  # Shape: (3, 3)
        
        # Трансформируем точки в систему координат камеры
        points_world = points - camera_position  # Shape: (N, 3)
        points_camera = (R_cam @ points_world.T).T  # Shape: (N, 3)
        
        # Разделяем на компоненты
        x_cam = points_camera[:, 0]  # Вправо
        y_cam = points_camera[:, 1]  # Вверх
        z_cam = points_camera[:, 2]  # Назад (отрицательный для точек перед камерой из-за -forward)
        
        # В системе координат камеры с -forward, z будет отрицательным для точек перед камерой
        # Инвертируем знак для правильной проекции
        z_cam = -z_cam  # Теперь z > 0 для точек перед камерой
        
        # Фильтруем точки перед камерой (z > 0)
        valid = (z_cam > self.near) & (z_cam < self.far * 2.0)
        
        if not np.any(valid):
            # Если нет точек, возвращаем черный кадр
            return image
        
        # Проверяем, сколько точек перед камерой
        points_in_front = np.sum(z_cam > self.near)
        if points_in_front == 0:
            return image
        
        # ===== ПРОЕКЦИЯ ЧЕРЕЗ ФОКАЛЬНУЮ ДЛИНУ =====
        # Вычисляем фокальную длину из FOV
        fx = fy = self.width / (2.0 * np.tan(np.radians(self.fov / 2.0)))
        cx = self.width / 2.0
        cy = self.height / 2.0
        
        # Проекция: x_img = fx * x_cam / z_cam + cx
        z_cam_valid = z_cam[valid]
        x_cam_valid = x_cam[valid]
        y_cam_valid = y_cam[valid]
        colors_valid = colors[valid]
        
        # Проецируем на изображение
        # Важно: деление на z_cam может дать очень большие значения, если z близко к 0
        # Фильтруем очень близкие точки, чтобы избежать деления на очень маленькие числа
        z_min_safe = max(self.near + 0.1, z_cam_valid.min() * 0.5)  # Безопасный минимум
        z_cam_valid = np.clip(z_cam_valid, z_min_safe, self.far * 2.0)
        
        # Проецируем все точки
        x_img = (fx * x_cam_valid / z_cam_valid + cx)
        y_img = (fy * y_cam_valid / z_cam_valid + cy)
        
        # Фильтруем точки в пределах изображения
        # Используем разумный запас
        margin = 100  # Запас для точек на границе
        in_bounds = (
            (x_img >= -margin) & (x_img < self.width + margin) &
            (y_img >= -margin) & (y_img < self.height + margin)
        )
        
        if not np.any(in_bounds):
            return image
        
        # Обрезаем координаты до границ изображения
        x_img_clipped = np.clip(x_img[in_bounds], 0, self.width - 1)
        y_img_clipped = np.clip(y_img[in_bounds], 0, self.height - 1)
        
        x_img = x_img_clipped.astype(int)
        y_img = y_img_clipped.astype(int)
        z_cam_valid_filtered = z_cam_valid[in_bounds]
        colors_valid = colors_valid[in_bounds]
        
        # ===== DEPTH ATTENUATION FORMULA =====
        # Затухание цвета и размера точки по глубине
        z_min, z_max = z_cam_valid_filtered.min(), z_cam_valid_filtered.max()
        z_range = z_max - z_min + 1e-6
        
        # Нормализованная глубина [0, 1]
        depth_normalized = (z_cam_valid_filtered - z_min) / z_range
        
        # Формула затухания: attenuation = 1 / (1 + alpha * depth^2)
        # Это создает более реалистичное затухание дальних объектов
        alpha = 2.0  # Параметр затухания
        depth_attenuation = 1.0 / (1.0 + alpha * depth_normalized ** 2)
        
        # Применяем затухание к цветам (дальние объекты темнее)
        colors_attenuated = colors_valid * depth_attenuation[:, np.newaxis]
        colors_attenuated = np.clip(colors_attenuated, 0, 1)
        
        # Размер точки также затухает с глубиной
        # Оптимальный размер для видимости строений
        # Адаптивный размер в зависимости от разрешения
        if self.width >= 1920:
            base_size = 5  # Увеличили для лучшей видимости строений
        elif self.width >= 1280:
            base_size = 4
        else:
            base_size = 3
        
        # Масштабирование с учетом глубины
        # Ближние точки больше, дальние меньше
        point_sizes = (base_size * 5.0 * depth_attenuation).astype(int)  # Увеличили множитель
        point_sizes = np.clip(point_sizes, 2, base_size * 8)  # Увеличили максимум для лучшей видимости
        
        # ===== Z-BUFFER И ОТРИСОВКА =====
        # Создаем Z-buffer для правильного порядка отрисовки
        z_buffer = np.full((self.height, self.width), np.inf)
        color_buffer = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Сортируем по глубине (дальние точки рисуем первыми)
        depth_order = np.argsort(-z_cam_valid_filtered)
        
        # OpenCV рисует пиксели
        for idx in depth_order:
            x, y = x_img[idx], y_img[idx]
            z = z_cam_valid_filtered[idx]
            color = colors_attenuated[idx]
            point_size = point_sizes[idx]
            
            # Проверяем, ближе ли эта точка к камере
            if z < z_buffer[y, x]:
                z_buffer[y, x] = z
                
                # Конвертируем цвет в BGR и uint8
                bgr_color = (color * 255).astype(np.uint8)[::-1]  # RGB -> BGR
                
                # Рисуем точку с антиалиасингом
                if point_size >= 2:
                    # Для больших точек используем заливку
                    cv2.circle(color_buffer, (x, y), point_size, bgr_color.tolist(), -1)
                else:
                    # Для маленьких точек рисуем минимум 1 пиксель
                    cv2.circle(color_buffer, (x, y), 1, bgr_color.tolist(), -1)
        
        image = color_buffer
        
        # Легкий blur для сглаживания (умеренный, чтобы не потерять детали)
        if len(x_img) > 50:
            # Адаптивный blur в зависимости от количества точек
            if len(x_img) < 1000:
                blur_size = 3  # Умеренный blur
            elif len(x_img) < 10000:
                blur_size = 5
            else:
                blur_size = 7
            # Используем нечетный размер для blur
            if blur_size % 2 == 0:
                blur_size += 1
            # Умеренный blur для сглаживания без потери деталей
            image = cv2.GaussianBlur(image, (blur_size, blur_size), 1.0)
        
        return image
    
    def _create_camera_matrix(self, eye: np.ndarray, target: np.ndarray, 
                             up: np.ndarray) -> np.ndarray:
        """
        Создает матрицу камеры (extrinsic) для Open3D
        
        Args:
            eye: Позиция камеры
            target: Точка, на которую смотрит камера
            up: Вектор "вверх"
            
        Returns:
            4x4 матрица преобразования
        """
        forward = target - eye
        forward = forward / (np.linalg.norm(forward) + 1e-6)
        
        right = np.cross(forward, up)
        right = right / (np.linalg.norm(right) + 1e-6)
        
        up = np.cross(right, forward)
        up = up / (np.linalg.norm(up) + 1e-6)
        
        # Open3D использует камеру с осью Z, направленной вперед
        # Создаем матрицу look-at
        matrix = np.eye(4)
        matrix[0, :3] = right
        matrix[1, :3] = up
        matrix[2, :3] = -forward
        matrix[3, :3] = eye
        
        return matrix
    
    def render_with_vertices(self, camera_position: np.ndarray,
                            camera_forward: np.ndarray,
                            camera_up: np.ndarray,
                            max_points: int = 100000) -> np.ndarray:
        """
        Рендерит кадр используя vertices (более детальная визуализация)
        
        Args:
            camera_position: Позиция камеры
            camera_forward: Вектор направления камеры
            camera_up: Вектор "вверх" камеры
            max_points: Максимальное количество точек для рендеринга
            
        Returns:
            Изображение кадра
        """
        vertices = self.scene_data.get('vertices')
        if vertices is None or self.point_cloud is None:
            return self.render_frame(camera_position, camera_forward, camera_up)
        
        # Если vertices слишком много, используем chunks
        if vertices['count'] > max_points:
            return self.render_frame(camera_position, camera_forward, camera_up)
        
        # TODO: Реализовать рендеринг с использованием vertices
        # Пока используем chunks
        return self.render_frame(camera_position, camera_forward, camera_up)

