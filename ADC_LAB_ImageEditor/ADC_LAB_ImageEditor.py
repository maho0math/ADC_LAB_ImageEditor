# -*- coding: utf-8 -*-
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

class UnifiedImageProcessingApp:
    def __init__(self, root_window):
        self.root_window = root_window
        self.root_window.title("Система цифровой обработки изображений")
        self.root_window.geometry("1100x700")
        self.root_window.configure(bg="#f0f0f0")
        
        self.original_image = None
        self.processed_image = None
        
        # Настройка стилей для более современного вида
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure("TFrame", background="#f0f0f0")
        self.style.configure("TLabel", background="#f0f0f0", font=("Segoe UI", 10))
        self.style.configure("TButton", font=("Segoe UI", 10, "bold"))
        
        self.initialize_user_interface()

    def initialize_user_interface(self):
        # Основной контейнер с отступами
        self.main_container = ttk.Frame(self.root_window, padding="20")
        self.main_container.pack(fill="both", expand=True)
        
        # Левая панель управления
        self.sidebar = ttk.Frame(self.main_container, width=300)
        self.sidebar.pack(side="left", fill="y", padx=(0, 20))
        
        # Блок загрузки файла
        self.file_frame = ttk.LabelFrame(self.sidebar, text=" Работа с файлом ", padding="10")
        self.file_frame.pack(fill="x", pady=(0, 15))
        
        self.load_image_button = ttk.Button(
            self.file_frame, 
            text="Открыть изображение", 
            command=self.execute_image_loading
        )
        self.load_image_button.pack(fill="x")
        
        # Блок настроек алгоритмов
        self.settings_frame = ttk.LabelFrame(self.sidebar, text=" Параметры обработки ", padding="10")
        self.settings_frame.pack(fill="x")
        
        ttk.Label(self.settings_frame, text="Категория (Лабораторная):").pack(anchor="w", pady=(5, 0))
        self.category_selector = ttk.Combobox(self.settings_frame, state="readonly", values=[
            "Яркостные преобразования (№4)", 
            "Фильтрация изображений (№5)", 
            "Сегментация и контуры (№6)"
        ])
        self.category_selector.current(0)
        self.category_selector.pack(fill="x", pady=5)
        self.category_selector.bind("<<ComboboxSelected>>", self.update_method_list)

        ttk.Label(self.settings_frame, text="Метод обработки:").pack(anchor="w", pady=(10, 0))
        self.method_selector = ttk.Combobox(self.settings_frame, state="readonly")
        self.method_selector.pack(fill="x", pady=5)
        self.method_selector.bind("<<ComboboxSelected>>", self.apply_selected_processing)

        ttk.Label(self.settings_frame, text="Значение параметра:").pack(anchor="w", pady=(10, 0))
        self.general_parameter_slider = tk.Scale(
            self.settings_frame, 
            from_=0, 
            to=255, 
            orient="horizontal", 
            resolution=0.1,
            bg="#f0f0f0",
            highlightthickness=0,
            command=self.apply_selected_processing
        )
        self.general_parameter_slider.set(128)
        self.general_parameter_slider.pack(fill="x", pady=5)

        # Правая область для вывода изображения
        self.display_frame = ttk.Frame(self.main_container, relief="sunken", borderwidth=1)
        self.display_frame.pack(side="right", fill="both", expand=True)
        
        self.image_preview_canvas = tk.Label(self.display_frame, bg="#dcdcdc")
        self.image_preview_canvas.pack(fill="both", expand=True)
        
        self.update_method_list()

    def update_method_list(self, event_data=None):
        category = self.category_selector.get()
        if "№4" in category:
            methods = ["Оригинал", "Полутоновое", "Бинарное", "Негатив", "Логарифмическое", "Степенное"]
        elif "№5" in category:
            methods = ["Сглаживание (H1)", "Сглаживание (H2)", "Сглаживание (H3)", "Резкость (H4)", "Усиление (H7)", "Медианный фильтр"]
        elif "№6" in category:
            methods = ["Линии (H10)", "Лапласиан (L1)", "Робертс", "Превитт", "Собел", "Кирш"]
        
        self.method_selector['values'] = methods
        self.method_selector.current(0)
        self.apply_selected_processing()

    def execute_image_loading(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Изображения", "*.bmp *.png *.pcx *.jpg")]
        )
        if file_path:
            self.original_image = cv2.imread(file_path)
            self.apply_selected_processing()

    def apply_selected_processing(self, event_data=None):
        if self.original_image is None:
            return
            
        category = self.category_selector.get()
        method = self.method_selector.get()
        parameter = self.general_parameter_slider.get()
        
        working_image = self.original_image.copy()

        if "№4" in category:
            if method == "Полутоновое":
                working_image = self.process_grayscale(working_image)
            elif method == "Бинарное":
                working_image = self.process_binary(working_image, parameter)
            elif method == "Негатив":
                working_image = 255 - working_image
            elif method == "Логарифмическое":
                working_image = self.process_logarithmic(working_image, parameter)
            elif method == "Степенное":
                working_image = self.process_power_law(working_image, parameter)

        elif "№5" in category:
            if method == "Сглаживание (H1)":
                kernel = np.ones((3,3), np.float32) / 9.0
                working_image = cv2.filter2D(working_image, -1, kernel)
            elif method == "Сглаживание (H2)":
                kernel = np.array([[1,1,1], [1,2,1], [1,1,1]], dtype=np.float32) / 10.0
                working_image = cv2.filter2D(working_image, -1, kernel)
            elif method == "Резкость (H4)":
                kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]], dtype=np.float32)
                working_image = cv2.filter2D(working_image, -1, kernel)
            elif method == "Усиление (H7)":
                kernel = np.array([[0,-1,0], [-1, parameter/10 + 4, -1], [0,-1,0]], dtype=np.float32)
                working_image = cv2.filter2D(working_image, -1, kernel)
            elif method == "Медианный фильтр":
                working_image = cv2.medianBlur(working_image, 5)

        elif "№6" in category:
            grayscale = cv2.cvtColor(working_image, cv2.COLOR_BGR2GRAY)
            edge_map = grayscale.copy()

            if method == "Линии (H10)":
                kernel = np.array([[-1,-1,-1], [2,2,2], [-1,-1,-1]], dtype=np.float32)
                edge_map = cv2.filter2D(grayscale, -1, kernel)
            elif method == "Лапласиан (L1)":
                kernel = np.array([[0,-1,0], [-1,4,-1], [0,-1,0]], dtype=np.float32)
                edge_map = cv2.filter2D(grayscale, -1, kernel)
            elif method == "Собел":
                grad_x = cv2.Sobel(grayscale, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(grayscale, cv2.CV_64F, 0, 1, ksize=3)
                edge_map = cv2.addWeighted(cv2.convertScaleAbs(grad_x), 0.5, cv2.convertScaleAbs(grad_y), 0.5, 0)
            elif method == "Кирш":
                edge_map = self.process_kirsch(grayscale)
            
            if method != "Оригинал":
                _, thresholded = cv2.threshold(edge_map, parameter, 255, cv2.THRESH_BINARY)
                working_image = cv2.cvtColor(thresholded, cv2.COLOR_GRAY2BGR)

        self.render_image(working_image)

    def process_grayscale(self, image):
        blue, green, red = image[:,:,0], image[:,:,1], image[:,:,2]
        grayscale = (0.3 * red + 0.59 * green + 0.11 * blue).astype(np.uint8)
        return cv2.cvtColor(grayscale, cv2.COLOR_GRAY2BGR)

    def process_binary(self, image, threshold_value):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    def process_logarithmic(self, image, constant_c):
        image_float = image.astype(float)
        max_val = np.max(image_float)
        scaling_factor = constant_c / np.log(1 + max_val) if max_val > 0 else 1
        result = scaling_factor * np.log(1 + image_float)
        return np.clip(result, 0, 255).astype(np.uint8)

    def process_power_law(self, image, gamma_value):
        normalized = image.astype(float) / 255.0
        result = np.power(normalized, gamma_value / 50.0)
        return (result * 255.0).astype(np.uint8)

    def process_kirsch(self, grayscale_image):
        kernels = [
            np.array([[5,5,5], [-3,0,-3], [-3,-3,-3]]), np.array([[-3,5,5], [-3,0,5], [-3,-3,-3]]),
            np.array([[-3,-3,5], [-3,0,5], [-3,-3,5]]), np.array([[-3,-3,-3], [-3,0,5], [-3,5,5]]),
            np.array([[-3,-3,-3], [-3,0,-3], [5,5,5]]), np.array([[-3,-3,-3], [5,0,-3], [5,5,-3]]),
            np.array([[5,-3,-3], [5,0,-3], [5,-3,-3]]), np.array([[5,5,-3], [5,0,-3], [-3,-3,-3]])
        ]
        max_response = np.zeros_like(grayscale_image, dtype=np.float32)
        for k in kernels:
            filtered = cv2.filter2D(grayscale_image.astype(np.float32), -1, k)
            max_response = np.maximum(max_response, filtered)
        return cv2.convertScaleAbs(max_response)

    def render_image(self, opencv_image):
        rgb_image = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)
        
        # Расчет размеров для вписывания в экран
        display_width, display_height = 750, 600
        pil_image.thumbnail((display_width, display_height))
        
        tk_image = ImageTk.PhotoImage(image=pil_image)
        self.image_preview_canvas.config(image=tk_image)
        self.image_preview_canvas.image = tk_image

if __name__ == "__main__":
    root = tk.Tk()
    app = UnifiedImageProcessingApp(root)
    root.mainloop()