"""
Модуль для генерации видео из камерных траекторий
"""

import numpy as np
import cv2
from typing import List, Dict, Optional
from pathlib import Path
import imageio
from renderer import SceneRenderer


class VideoGenerator:
    """Класс для генерации видео"""
    
    def __init__(self, width: int = 1920, height: int = 1080, fps: int = 30,
                 scene_data: Optional[Dict] = None):
        """
        Инициализация генератора видео
        
        Args:
            width: Ширина видео
            height: Высота видео
            fps: Кадров в секунду
            scene_data: Данные сцены для рендеринга (опционально)
        """
        # Округляем размеры до кратных 16 для совместимости с codec
        # Но сохраняем оригинальные значения для рендеринга
        self.width = width
        self.height = height
        self.fps = fps
        # Для codec используем размеры, кратные 16
        self.video_width = (width // 16) * 16
        self.video_height = (height // 16) * 16
        self.scene_data = scene_data
        self.renderer = None
        
        if scene_data is not None:
            try:
                # Используем углы chunks для более детальной визуализации
                # Для больших сцен используем 8 точек (углы), для маленьких - 27 (сетка)
                chunks = scene_data.get('chunks', {})
                if chunks and 'bounds' in chunks:
                    chunk_count = len(chunks['bounds'])
                    # Используем центры chunks + несколько точек для лучшей визуализации
                    # Для больших сцен используем больше точек
                    if chunk_count > 20000:
                        points_per_chunk = 27  # 3x3x3 сетка для больших сцен
                    elif chunk_count > 10000:
                        points_per_chunk = 64  # 4x4x4 сетка
                    else:
                        points_per_chunk = 125  # 5x5x5 сетка
                else:
                    points_per_chunk = 27  # По умолчанию - 3x3x3
                
                self.renderer = SceneRenderer(
                    scene_data, width, height,
                    use_chunk_corners=True,
                    points_per_chunk=points_per_chunk
                )
            except Exception as e:
                print(f"Предупреждение: не удалось создать рендерер: {e}")
                print("Будет использован placeholder рендеринг")
        
    def generate_video(self, camera_frames: List[Dict], output_path: str,
                      render_function=None) -> str:
        """
        Генерирует видео из камерных кадров
        
        Args:
            camera_frames: Список кадров с позицией и ориентацией камеры
            output_path: Путь для сохранения видео
            render_function: Функция для рендеринга кадра (если None, используется автоматический выбор)
            
        Returns:
            Путь к созданному видео
        """
        if render_function is None:
            # Автоматически выбираем функцию рендеринга
            if self.renderer is not None:
                render_function = self._render_with_scene
            else:
                render_function = self._placeholder_render
        
        frames = []
        print(f"Генерация {len(camera_frames)} кадров...")
        
        total_frames = len(camera_frames)
        print(f"Всего кадров для рендеринга: {total_frames}")
        
        for i, frame_data in enumerate(camera_frames):
            # Показываем прогресс каждые 10% или каждые 30 кадров
            if i % max(1, total_frames // 10) == 0 or i % 30 == 0:
                progress = (i / total_frames) * 100
                print(f"Обработано {i}/{total_frames} кадров ({progress:.1f}%)")
            
            # Рендерим кадр
            try:
                frame = render_function(frame_data, i)
                frames.append(frame)
            except Exception as e:
                print(f"Ошибка при рендеринге кадра {i}: {e}")
                # Используем placeholder в случае ошибки
                frame = self._placeholder_render(frame_data, i)
                frames.append(frame)
        
        # Сохраняем видео
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Если размеры не кратны 16, изменяем размер кадров
        if self.width != self.video_width or self.height != self.video_height:
            print(f"Изменение размера кадров: {self.width}x{self.height} -> {self.video_width}x{self.video_height}")
            resized_frames = []
            for frame in frames:
                resized = cv2.resize(frame, (self.video_width, self.video_height), interpolation=cv2.INTER_LINEAR)
                resized_frames.append(resized)
            frames = resized_frames
        
        print(f"Сохранение видео в {output_path}...")
        imageio.mimsave(str(output_path), frames, fps=self.fps, codec='libx264', quality=8)
        
        print(f"Видео успешно создано: {output_path}")
        return str(output_path)
    
    def _render_with_scene(self, frame_data: Dict, frame_num: int) -> np.ndarray:
        """
        Рендерит кадр используя рендерер сцены
        
        Args:
            frame_data: Данные кадра
            frame_num: Номер кадра
            
        Returns:
            Изображение кадра
        """
        if self.renderer is None:
            return self._placeholder_render(frame_data, frame_num)
        
        pos = frame_data['position']
        forward = frame_data['forward']
        up = frame_data['up']
        
        return self.renderer.render_frame(pos, forward, up)
    
    def _placeholder_render(self, frame_data: Dict, frame_num: int) -> np.ndarray:
        """
        Placeholder функция для рендеринга (создает визуализацию траектории)
        
        Args:
            frame_data: Данные кадра
            frame_num: Номер кадра
            
        Returns:
            Изображение кадра
        """
        # Создаем черный кадр
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Рисуем информацию о камере
        pos = frame_data['position']
        forward = frame_data['forward']
        
        # Текст с информацией
        text = f"Frame: {frame_num}"
        cv2.putText(frame, text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (255, 255, 255), 2)
        
        text = f"Position: ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"
        cv2.putText(frame, text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2)
        
        text = f"Forward: ({forward[0]:.2f}, {forward[1]:.2f}, {forward[2]:.2f})"
        cv2.putText(frame, text, (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2)
        
        # Рисуем простую визуализацию направления
        center_x, center_y = self.width // 2, self.height // 2
        
        # Вектор направления (проецируем на 2D)
        dir_2d = np.array([forward[0], forward[1]]) * 100
        end_point = (int(center_x + dir_2d[0]), int(center_y + dir_2d[1]))
        
        cv2.circle(frame, (center_x, center_y), 10, (0, 255, 0), -1)
        cv2.arrowedLine(frame, (center_x, center_y), end_point, (0, 255, 0), 3)
        
        return frame
    
    def render_with_gaussian_splatting(self, frame_data: Dict, 
                                      scene_data: Dict) -> np.ndarray:
        """
        Рендерит кадр используя Gaussian Splatting (требует интеграции с рендерером)
        
        Args:
            frame_data: Данные кадра
            scene_data: Данные сцены
            
        Returns:
            Изображение кадра
        """
        # Используем текущий рендерер (point cloud)
        # TODO: Интеграция с полноценным Gaussian Splatting renderer
        # Это требует использования специализированных библиотек или инструментов
        # Например, diff-gaussian-rasterization или аналогичные
        
        if self.renderer is not None:
            pos = frame_data['position']
            forward = frame_data['forward']
            up = frame_data['up']
            return self.renderer.render_frame(pos, forward, up)
        
        return self._placeholder_render(frame_data, frame_data.get('frame', 0))

