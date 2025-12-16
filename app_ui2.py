import sys
import cv2
import os
import time
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox, QScrollArea, QGroupBox, QFrame
from PyQt5.QtCore import Qt, QTimer, QPoint, QPropertyAnimation, QEasingCurve, QRect
from PyQt5.QtGui import QPixmap, QImage, QPainter, QColor, QPen, QIcon, QLinearGradient
from ultralytics import YOLOv10
class FloatingPanel(QWidget):#悬浮窗
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setStyleSheet("""background-color: #ffffff;
                                  border-radius: 10px; 
                                  padding: 15px;
                                  color: cyan;
                                  border: 1px solid #dddddd;""")
        



    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.old_pos = event.globalPos()

    def mouseMoveEvent(self, event):
        if self.dragging:
            delta = event.globalPos() - self.old_pos
            self.move(self.x() + delta.x(), self.y() + delta.y())
            self.old_pos = event.globalPos()

    def mouseReleaseEvent(self, event):
        self.dragging = False


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_image_path = None
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setWindowTitle("DermoSight - 智能皮肤病变检测系统")
        self.timer = None  # 将在需要时初始化
        self.cap = None
        self.detection_results = []
        self.chat_history = []  # 确保此属性存在，因为open_folder方法中使用
        
        # 窗口拖动和调整大小相关属性
        self.is_dragging = False
        self.is_resizing = False
        self.drag_pos = QPoint()
        self.resize_start_pos = QPoint()
        self.resize_edge = None
        self.original_geometry = None
        self.is_fullscreen = False
        self.min_width = 800
        self.min_height = 600
        
        try:
            # 加载 YOLOv10 模型
            model_path = os.path.join(os.path.dirname(__file__), 'runs/detect/train5/weights/best.pt')
            if os.path.exists(model_path):
                self.model = YOLOv10(model_path)
                self.model.conf = 0.85  # 设置检测置信度阈值
            else:
                self.model = None
                QMessageBox.warning(self, "模型加载警告", f"无法找到模型文件: {model_path}\n将使用默认模型进行检测。")
        except Exception as e:
            self.model = None
            QMessageBox.critical(self, "模型加载错误", f"加载YOLOv10模型失败: {str(e)}")

        # 图标路径处理
        icon_path = os.path.join(os.path.dirname(__file__), 'tubiao.png')
        
        # 数据库路径处理
        db_dir = os.path.join(os.path.dirname(__file__), 'data')
        os.makedirs(db_dir, exist_ok=True)
        self.db_path = os.path.join(db_dir, 'ai_records.db')
        self.model.conf = 0.85  # 设置检测置信度阈值
        # 计算屏幕中心位置
        screen = QApplication.primaryScreen().geometry()
        window_width, window_height = 1200, 800
        x = (screen.width() - window_width) // 2
        y = (screen.height() - window_height) // 2
        self.setGeometry(x, y, window_width, window_height)
        
        # 定义按钮样式
        self.btn_style_primary = """
            QPushButton {
                background-color: #4a90e2; /* 更现代的蓝色 */
                color: white;
                border: none;
                padding: 12px 24px; /* 增加内边距 */
                border-radius: 8px; /* 调整圆角 */
                min-width: 120px; /* 增加最小宽度 */
                font-weight: bold;
                font-size: 14px; /* 调整字体大小 */
                transition: background-color 0.3s ease; /* 添加过渡效果 */
            }
            QPushButton:hover {
                background-color: #357abd; /* 悬停时颜色变深 */
            }
            QPushButton:pressed {
                background-color: #2a65a0; /* 按下时颜色更深 */
            }
        """
        self.btn_style_secondary = """
            QPushButton {
                background-color: #50c878; /* 柔和的绿色 */
                color: white;
                border: none;
                padding: 12px 24px;
                border-radius: 8px;
                min-width: 120px;
                font-weight: bold;
                font-size: 14px;
                transition: background-color 0.3s ease;
            }
            QPushButton:hover {
                background-color: #3aa05f; /* 悬停时颜色变深 */
            }
            QPushButton:pressed {
                background-color: #2d7c4a; /* 按下时颜色更深 */
            }
        """
        self.btn_style_warning = """
            QPushButton {
                background-color: #f1c40f; /* 鲜艳的黄色 */
                color: #333333; /* 深色文字以提高对比度 */
                border: none;
                padding: 12px 24px;
                border-radius: 8px;
                min-width: 120px;
                font-weight: bold;
                font-size: 14px;
                transition: background-color 0.3s ease;
            }
            QPushButton:hover {
                background-color: #d4ac0d; /* 悬停时颜色变深 */
            }
            QPushButton:pressed {
                background-color: #b7950b; /* 按下时颜色更深 */
            }
        """
        
        self.setStyleSheet("""
            QMainWindow {
                border: 3px solid #c0a15f;
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #f5f5f5, stop:1 #e0e0e0);
            }
            QMainWindow * {
                border: none;
            }
        """)
        
        # 设置渐变背景
        gradient = QLinearGradient(0, 0, 0, self.height())
        gradient.setColorAt(0, QColor(235, 233, 228))
        gradient.setColorAt(1, QColor(235, 233, 228))
        self.setAutoFillBackground(True)
        p = self.palette()
        p.setBrush(self.backgroundRole(), gradient)
        self.setPalette(p)
        
        # 创建菜单栏
        self.create_menu_bar()

        # 移除对话框相关设置
        
    def create_menu_bar(self):
        menu_bar = self.menuBar()
        menu_bar.setStyleSheet("background-color: #1fde6c; color: black;")
        
        # 添加图标和标题
        icon_label = QLabel()
        icon_path = os.path.join(os.path.dirname(__file__), 'tubiao.png')
        if os.path.exists(icon_path):
            icon_label.setPixmap(QPixmap(icon_path).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            icon_label.setText("图标")
        icon_label.setStyleSheet("border-radius: 10px;")
        
        title_label = QLabel("DermoSight")
        title_label.setStyleSheet("font-family: 黑体; font-size: 25px; color: black; padding: 0 15px;")
        
        title_widget = QWidget()
        title_layout = QHBoxLayout(title_widget)
        title_layout.addWidget(icon_label)
        title_layout.addWidget(title_label)
        title_layout.setContentsMargins(0, 0, 0, 0)
        menu_bar.setCornerWidget(title_widget, Qt.TopLeftCorner)
        
        # 添加控制按钮（最小化、全屏、关闭）
        btn_size = 30
        
        # 最小化按钮
        minimize_btn = QPushButton()
        minimize_btn.setFixedSize(btn_size, btn_size)
        minimize_btn.setStyleSheet("""
            QPushButton {
                background-color: #f39c12;
                border: none;
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 15px; /* 圆形按钮 */
                qproperty-text: "−";
            }
            QPushButton:hover {
                background-color: #e67e22;
            }
            QPushButton:pressed {
                background-color: #d35400;
            }
        """)
        minimize_btn.clicked.connect(self.showMinimized)
        
        # 全屏/恢复按钮
        self.fullscreen_btn = QPushButton()
        self.fullscreen_btn.setFixedSize(btn_size, btn_size)
        self.fullscreen_btn.setStyleSheet("""
            QPushButton {
                background-color: #2ecc71;
                border: none;
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 15px; /* 圆形按钮 */
                qproperty-text: "□";
            }
            QPushButton:hover {
                background-color: #27ae60;
            }
            QPushButton:pressed {
                background-color: #1e8449;
            }
        """)
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        
        # 关闭按钮
        close_btn = QPushButton()
        close_btn.setFixedSize(btn_size, btn_size)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                border: none;
                color: white;
                font-size: 16px;
                font-weight: bold;
                border-radius: 15px; /* 圆形按钮 */
                qproperty-text: "×";
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
            QPushButton:pressed {
                background-color: #a93226;
            }
        """)
        close_btn.clicked.connect(self.close)
        
        # 控制按钮布局
        control_widget = QWidget()
        control_layout = QHBoxLayout(control_widget)
        control_layout.addWidget(minimize_btn)
        control_layout.addSpacing(5)
        control_layout.addWidget(self.fullscreen_btn)
        control_layout.addSpacing(5)
        control_layout.addWidget(close_btn)
        control_layout.setContentsMargins(0, 0, 10, 0)
        control_layout.setAlignment(Qt.AlignRight)
        menu_bar.setCornerWidget(control_widget, Qt.TopRightCorner)
        

        
        # 主布局
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        # 添加动画效果
        self.animation = QPropertyAnimation(main_widget, b"windowOpacity")
        self.animation.setDuration(500)
        self.animation.setStartValue(0)
        self.animation.setEndValue(1)
        self.animation.start()
        
        # 左侧区域（视觉处理）
        left_panel = QWidget()
        left_panel.setStyleSheet("""
            background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #f5f5f5, stop:1 #e0e0e0);
            border-radius: 10px; 
            padding: 10px;
            color: #333333;
            border: 1px solid #dddddd;
        """)
        left_layout = QVBoxLayout(left_panel)
        
        # 摄像头预览区域
        self.camera_label = QLabel("点击下方按钮开始为您的皮肤状况进行检测")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setStyleSheet("background-color: white; border: 2px solid #fff2cc; min-height: 300px; font-size: 32px; font-weight: bold; color: rgba(51, 51, 51, 0.5);")
        left_layout.addWidget(self.camera_label)
        
        # 摄像头控制按钮
        cam_btn_layout = QHBoxLayout()
        self.start_cam_btn = QPushButton("\U0001F4F7 开启摄像头检测") # Camera icon
        self.stop_cam_btn = QPushButton("\U000023F9 停止") # Stop icon
        self.start_cam_btn.setStyleSheet(self.btn_style_secondary) # 使用次要样式
        self.stop_cam_btn.setStyleSheet(self.btn_style_warning) # 使用警告样式
        cam_btn_layout.addWidget(self.start_cam_btn)
        cam_btn_layout.addWidget(self.stop_cam_btn)
        left_layout.addLayout(cam_btn_layout)
        
        # 图片操作按钮
        img_btn_layout = QHBoxLayout()
        self.open_video_btn = QPushButton("\U0001F4FD 视频检测")
        self.open_folder_btn = QPushButton("\U0001F4C2 文件夹检测")
        self.clear_img_btn = QPushButton("查看历史记录")
        self.add_image_btn = QPushButton("\U0001F5BC 选择分析图片")

        # 设置按钮样式
        self.open_video_btn.setStyleSheet(self.btn_style_primary)
        self.open_folder_btn.setStyleSheet(self.btn_style_primary)
        self.clear_img_btn.setStyleSheet(self.btn_style_secondary) # 使用次要样式
        self.add_image_btn.setStyleSheet(self.btn_style_primary)

        img_btn_layout.addWidget(self.open_video_btn)
        img_btn_layout.addWidget(self.open_folder_btn)
        img_btn_layout.addWidget(self.add_image_btn)
        img_btn_layout.addWidget(self.clear_img_btn)
        left_layout.addLayout(img_btn_layout)
        
        ## 连接按钮信号
        self.clear_img_btn.clicked.connect(self.open_runs_folder)
        
        main_layout.addWidget(left_panel, stretch=3)
        
        # 右侧面板 - 简化版，仅保留必要功能
        right_panel = QWidget()
        right_panel.setStyleSheet("""
            background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #f5f5f5, stop:1 #e0e0e0);
            border-radius: 10px; 
            padding: 10px;
            color: #333333;
            border: 1px solid #dddddd;
        """)
        right_layout = QVBoxLayout(right_panel)
        
        # 添加说明标签
        info_label = QLabel("DermoSight - 皮肤病变检测系统")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #4a90e2; margin-bottom: 20px;")
        right_layout.addWidget(info_label)
        
        # 功能说明文本
        features_text = """
系统功能：
• 摄像头实时检测
• 图片上传分析
• 视频文件处理
• 文件夹批量检测
• 检测结果保存

使用说明：
1. 点击左侧按钮开始检测
2. 检测结果会显示在左侧预览区
3. 所有结果自动保存在runs/detect目录
        """
        features_label = QLabel(features_text)
        features_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        features_label.setWordWrap(True)
        features_label.setStyleSheet("font-size: 14px; color: #333333; padding: 10px; background-color: white; border-radius: 8px;")
        right_layout.addWidget(features_label)
        
        # 添加一个结果统计区域
        stats_label = QLabel("检测统计信息将显示在这里")
        stats_label.setAlignment(Qt.AlignCenter)
        stats_label.setStyleSheet("font-size: 14px; color: #666666; margin-top: 20px; padding: 10px; background-color: #f0f0f0; border-radius: 8px;")
        right_layout.addWidget(stats_label)
        
        main_layout.addWidget(right_panel, stretch=1)
        
        # 初始化悬浮面板
        self.floating_panel = FloatingPanel(self)
        self.floating_panel.move(50, 150)

        # 粒子动画定时器
        self.particle_animation = QPropertyAnimation(self, b"windowOpacity")
        self.loading_particles = []

        # 初始化摄像头
        self.cap = None
        self.timer = QTimer()
        
        # 初始化数据库路径（备用）
        db_dir = os.path.join(os.path.dirname(__file__), 'data')
        os.makedirs(db_dir, exist_ok=True)
        self.db_path = os.path.join(db_dir, 'ai_records.db')

        # 连接信号槽
        # 连接按钮信号
        self.setup_connections()
    
    # 数据库功能已移除
    
    def setup_connections(self):#连接信号槽
        self.start_cam_btn.clicked.connect(self.start_camera)#开始摄像头
        self.stop_cam_btn.clicked.connect(lambda: [self.stop_camera(), self.clear_image()])#停止摄像头
        self.add_image_btn.clicked.connect(self.add_analysis_image)#添加分析图片
        self.open_video_btn.clicked.connect(self.open_video)# 打开视频
        self.open_folder_btn.clicked.connect(self.open_folder)# 打开文件夹
        self.clear_img_btn.clicked.connect(self.open_runs_folder)# 查看历史记录
        # 定时器连接将在start_camera中设置，以避免引用未初始化的定时器
    
    def show_loading_effect(self):
        self.particle_animation.setDuration(1500)
        self.particle_animation.setEasingCurve(QEasingCurve.OutQuint)
        self.particle_animation.setStartValue(0.5)
        self.particle_animation.setEndValue(1.0)
        self.particle_animation.start()

        # 创建粒子效果控件
        self.particle_widget = QWidget(self)
        self.particle_widget.setGeometry(QRect(100, 100, 200, 200))
        self.particle_widget.setStyleSheet("background-color: transparent;")
        self.particle_timer = QTimer()
        self.particle_timer.timeout.connect(self.update_particles)
        self.particle_timer.start(50)
        self.particles = []

    def mousePressEvent(self, event):
        # 窗口拖动和调整大小处理
        if event.button() == Qt.LeftButton:
            # 检查是否点击了窗口边缘，用于调整大小
            self.resize_edge = self.get_resize_edge(event.pos())
            if self.resize_edge:
                self.is_resizing = True
                self.resize_start_pos = event.globalPos()
                self.original_geometry = self.geometry()
                event.accept()
            else:
                # 检查是否点击了交互组件
                widget = self.childAt(event.pos())
                if widget is None or isinstance(widget, (QMainWindow, QWidget)) and not isinstance(widget, (QPushButton, QLabel)):
                    # 整个窗口区域都可拖动
                    self.is_dragging = True
                    self.drag_pos = event.globalPos() - self.frameGeometry().topLeft()
                    event.accept()
                else:
                    # 点击了交互组件，不触发窗口拖动
                    super().mousePressEvent(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # 更新鼠标光标
        if not self.is_resizing:
            edge = self.get_resize_edge(event.pos())
            self.set_cursor_by_edge(edge)
        
        # 处理窗口拖动
        if self.is_dragging:
            self.move(event.globalPos() - self.drag_pos)
            event.accept()
        # 处理窗口大小调整
        elif self.is_resizing and self.resize_edge:
            self.resize_window(event.globalPos())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.is_dragging = False
        self.is_resizing = False
        self.resize_edge = None
        # 恢复默认光标
        self.setCursor(Qt.ArrowCursor)
        event.accept()
        super().mouseReleaseEvent(event)

    def is_draggable_area(self, pos):
        # 标题栏区域可拖动
        return True

    def get_resize_edge(self, pos):
        # 检测鼠标是否在窗口边缘，返回对应的调整方向
        margin = 8
        rect = self.rect()
        
        if pos.x() < margin and pos.y() < margin:
            return 'top-left'
        elif pos.x() > rect.width() - margin and pos.y() < margin:
            return 'top-right'
        elif pos.x() < margin and pos.y() > rect.height() - margin:
            return 'bottom-left'
        elif pos.x() > rect.width() - margin and pos.y() > rect.height() - margin:
            return 'bottom-right'
        elif pos.x() < margin:
            return 'left'
        elif pos.x() > rect.width() - margin:
            return 'right'
        elif pos.y() < margin:
            return 'top'
        elif pos.y() > rect.height() - margin:
            return 'bottom'
        return None

    def set_cursor_by_edge(self, edge):
        # 根据边缘设置相应的鼠标光标
        if edge in ['top-left', 'bottom-right']:
            self.setCursor(Qt.SizeFDiagCursor)
        elif edge in ['top-right', 'bottom-left']:
            self.setCursor(Qt.SizeBDiagCursor)
        elif edge in ['left', 'right']:
            self.setCursor(Qt.SizeHorCursor)
        elif edge in ['top', 'bottom']:
            self.setCursor(Qt.SizeVerCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def resize_window(self, global_pos):
        # 根据鼠标位置和边缘调整窗口大小
        delta = global_pos - self.resize_start_pos
        new_geo = QRect(self.original_geometry)
        
        if self.resize_edge in ['top', 'top-left', 'top-right']:
            new_height = max(self.min_height, self.original_geometry.height() - delta.y())
            new_y = self.original_geometry.y() + (self.original_geometry.height() - new_height)
            new_geo.setY(new_y)
            new_geo.setHeight(new_height)
        
        if self.resize_edge in ['bottom', 'bottom-left', 'bottom-right']:
            new_height = max(self.min_height, self.original_geometry.height() + delta.y())
            new_geo.setHeight(new_height)
        
        if self.resize_edge in ['left', 'top-left', 'bottom-left']:
            new_width = max(self.min_width, self.original_geometry.width() - delta.x())
            new_x = self.original_geometry.x() + (self.original_geometry.width() - new_width)
            new_geo.setX(new_x)
            new_geo.setWidth(new_width)
        
        if self.resize_edge in ['right', 'top-right', 'bottom-right']:
            new_width = max(self.min_width, self.original_geometry.width() + delta.x())
            new_geo.setWidth(new_width)
        
        self.setGeometry(new_geo)

    def paintEvent(self, event):#粒子动画
        if hasattr(self, 'particles'):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            for p in self.particles:
                painter.setBrush(QColor(77, 166, 255, p['alpha']))
                painter.drawEllipse(p['x'], p['y'], p['size'], p['size'])

    def update_particles(self):#粒子动画
        import random
        if len(self.particles) < 30:
            self.particles.append({
                'x': random.randint(0, 200),
                'y': 200,
                'size': random.randint(5, 15),
                'speed': random.uniform(1.5, 3.0),
                'alpha': 255
            })
        for p in self.particles:
            p['y'] -= p['speed']
            p['alpha'] -= 8
            if p['alpha'] < 0:
                self.particles.remove(p)
        self.update()
    # toggle_menu方法已移除 - 不再需要菜单功能
    
    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)  # 30ms更新一次
    
    def stop_camera(self):#
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.camera_label.clear()
        self.camera_label.setText("摄像头预览")
    
    def clear_image(self):
        self.camera_label.clear()
        self.camera_label.setText("点击下方按钮开始为您的皮肤状况进行检测")
    
    def update_frame(self):#更新摄像头
        ret, frame = self.cap.read()
        if ret:
            # 使用YOLOv10模型进行检测
            results = self.model(frame)
            annotated_frame = results[0].plot() # 获取标注后的帧
            
            # 转换颜色空间以便在Qt中正确显示
            annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = annotated_frame_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(annotated_frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.camera_label.setPixmap(pixmap.scaled(self.camera_label.size(), Qt.KeepAspectRatio))
    
        # 存储检测结果
        self.detection_results = []
        self.current_image_path = None  # 初始化图片路径属性
   

    def add_analysis_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.jpeg)")
        if file_path:
            self.current_image_path = file_path
            # 执行YOLOv10检测
            img = cv2.imread(file_path)
            results = self.model.predict(img)[0]
            
            # 绘制检测结果
            plotted_img = results.plot()
            plotted_img = cv2.cvtColor(plotted_img, cv2.COLOR_BGR2RGB)
            h, w, ch = plotted_img.shape
            bytes_per_line = ch * w
            q_img = QImage(plotted_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            self.camera_label.setPixmap(pixmap.scaled(self.camera_label.size(), Qt.KeepAspectRatio))
            
            # 保存检测结果
            save_dir = os.path.join("runs", "detect", "predict")
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, os.path.basename(file_path))
            cv2.imwrite(save_path, plotted_img)            
            QMessageBox.information(self, "保存成功", f"图片已保存至:\n{os.path.abspath(save_path)}")



        
    def open_video(self):
        options = QFileDialog.Options()
        video_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov);;所有文件 (*)", options=options)
        if video_path:
            # 初始化视频处理
            self.cap = cv2.VideoCapture(video_path)
            self.timer = QTimer()
            self.timer.timeout.connect(self.process_video_frame)
            self.timer.start(30)
    
    def process_video_frame(self):#处理视频帧
        ret, frame = self.cap.read()
        if ret:
            # 使用YOLOv10模型进行检测
            results = self.model(frame)
            annotated_frame = results[0].plot()
            
            # 转换并显示标注后的画面
            h, w, ch = annotated_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(annotated_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.camera_label.setPixmap(QPixmap.fromImage(q_img).scaled(
                self.camera_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def toggle_camera(self, checked):#切换摄像头
        if checked:
            self.start_camera()
        else:
            self.stop_camera()
                
    def open_runs_folder(self):
        import os
        runs_path = os.path.join(os.path.dirname(__file__), "runs", "detect")
        os.startfile(runs_path)
    
    def toggle_fullscreen(self):
        # 切换全屏状态
        if not self.is_fullscreen:
            # 记录当前窗口状态
            self.original_geometry = self.geometry()
            # 设置为全屏
            screen = QApplication.primaryScreen().geometry()
            self.setGeometry(screen)
            self.is_fullscreen = True
            # 更新按钮文本
            self.fullscreen_btn.setText("◱")
        else:
            # 恢复原始尺寸和位置
            if self.original_geometry:
                self.setGeometry(self.original_geometry)
            self.is_fullscreen = False
            # 更新按钮文本
            self.fullscreen_btn.setText("□")
    def open_folder(self):
        try:
            folder_path = QFileDialog.getExistingDirectory(self, "选择检测文件夹")
            if folder_path:
                self.chat_history.append(f"开始批量检测文件夹: {folder_path}")
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
                
                # 创建保存目录
                save_dir = os.path.join("runs", "detect", "folder_results")
                os.makedirs(save_dir, exist_ok=True)
                
                # 创建检测结果汇总文件
                summary_file = os.path.join(save_dir, "detection_summary.txt")
                with open(summary_file, "w", encoding="utf-8") as f:
                    f.write(f"文件夹 {folder_path} 检测结果汇总\n")
                    f.write("=" * 50 + "\n")
                
                detected_count = 0
                for filename in os.listdir(folder_path):
                    if os.path.splitext(filename)[1].lower() in image_extensions:
                        file_path = os.path.join(folder_path, filename)

                        results = self.model(file_path)
                        
                        # 保存检测结果图像
                        result_img = results[0].plot()
                        save_path = os.path.join(save_dir, filename)
                        cv2.imwrite(save_path, result_img)
                        
                        # 处理不同输出格式
                        if isinstance(results, dict):
                            preds = results['boxes']
                        else:
                            preds = results[0].boxes
                        
                        # 记录检测结果
                        result_str = f"{filename}检测到{len(preds)}个目标"
                        self.chat_history.append(result_str)
                        detected_count += 1
                        
                        # 写入汇总文件
                        with open(summary_file, "a", encoding="utf-8") as f:
                            f.write(f"文件: {filename}\n")
                            f.write(f"检测到 {len(preds)} 个目标\n")
                            for i, box in enumerate(preds):
                                cls_id = int(box.cls[0].item())
                                conf = float(box.conf[0].item())
                                f.write(f"  目标 {i+1}: 类别={results[0].names[cls_id]}, 置信度={conf:.2f}\n")
                            f.write("---\n")
                
                # 显示完成消息并提供打开结果文件夹的选项
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("检测完成")
                msg_box.setText(f"文件夹检测已完成，共处理 {detected_count} 个图像文件。")
                msg_box.setInformativeText("是否打开结果文件夹查看详细结果？")
                msg_box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
                msg_box.setDefaultButton(QMessageBox.Yes)
                
                if msg_box.exec_() == QMessageBox.Yes:
                    os.startfile(save_dir)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"检测失败: {str(e)}")


if __name__ == "__main__":
    import traceback
    try:
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        error_message = f"程序运行出错: {str(e)}"
        error_trace = traceback.format_exc()
        print(error_message)
        print(error_trace)
        # 保存错误信息到文件
        with open('error_log.txt', 'w', encoding='utf-8') as f:
            f.write(error_message + '\n\n')
            f.write(error_trace)
        # 显示错误对话框
        QMessageBox.critical(None, "错误", error_message)
        sys.exit(1)