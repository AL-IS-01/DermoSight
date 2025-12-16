import sys
import cv2
import os
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap, QImage
from ultralytics import YOLOv10

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DermoSight - 智能皮肤病变检测系统")
        
        # 基本属性初始化
        self.cap = None
        self.timer = None
        self.model = None
        
        # 设置窗口大小
        self.setGeometry(100, 100, 1000, 700)
        
        # 尝试加载模型
        self.load_model()
        
        # 创建UI
        self.init_ui()
    
    def load_model(self):
        try:
            model_path = os.path.join(os.path.dirname(__file__), 'runs/detect/train5/weights/best.pt')
            if os.path.exists(model_path):
                self.model = YOLOv10(model_path)
                self.model.conf = 0.85
                print("模型加载成功")
            else:
                QMessageBox.warning(self, "警告", f"无法找到模型文件: {model_path}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}")
    
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧面板 - 包含按钮和图像显示
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 按钮容器
        button_container = QWidget()
        button_layout = QHBoxLayout(button_container)
        
        # 按钮
        self.start_camera_btn = QPushButton("开始摄像头")
        self.stop_camera_btn = QPushButton("停止摄像头")
        self.select_img_btn = QPushButton("选择图片")
        
        button_layout.addWidget(self.start_camera_btn)
        button_layout.addWidget(self.stop_camera_btn)
        button_layout.addWidget(self.select_img_btn)
        
        # 图像显示标签
        self.image_label = QLabel("图像将在这里显示")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #ddd; background-color: #f5f5f5;")
        
        left_layout.addWidget(button_container)
        left_layout.addWidget(self.image_label, 1)
        
        # 右侧面板 - 信息区域
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        info_label = QLabel("DermoSight - 皮肤病变检测系统")
        info_label.setAlignment(Qt.AlignCenter)
        info_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #4a90e2;")
        
        features_text = """
系统功能：
• 摄像头实时检测
• 图片上传分析
• 检测结果保存

使用说明：
1. 点击左侧按钮开始检测
2. 检测结果会显示在左侧预览区
3. 所有结果自动保存在runs/detect目录
        """
        features_label = QLabel(features_text)
        features_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        features_label.setWordWrap(True)
        
        right_layout.addWidget(info_label)
        right_layout.addWidget(features_label, 1)
        
        # 添加到主布局
        main_layout.addWidget(left_panel, 2)
        main_layout.addWidget(right_panel, 1)
        
        # 设置连接
        self.setup_connections()
    
    def setup_connections(self):
        self.start_camera_btn.clicked.connect(self.start_camera)
        self.stop_camera_btn.clicked.connect(self.stop_camera)
        self.select_img_btn.clicked.connect(self.select_image)
    
    def start_camera(self):
        try:
            self.stop_camera()  # 确保之前的摄像头已关闭
            self.cap = cv2.VideoCapture(0)
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.update_frame)
            self.timer.start(30)  # 每30毫秒更新一次
        except Exception as e:
            QMessageBox.critical(self, "错误", f"启动摄像头失败: {str(e)}")
    
    def stop_camera(self):
        if self.timer:
            self.timer.stop()
            self.timer = None
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def update_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 如果模型存在，进行检测
                if self.model:
                    results = self.model(frame)
                    # 获取绘制了检测结果的帧
                    frame = results[0].plot()
                
                # 转换为Qt图像格式并显示
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                q_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.image_label.setPixmap(QPixmap.fromImage(q_image).scaled(
                    self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def select_image(self):
        try:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
            
            if file_path:
                # 读取图片
                image = cv2.imread(file_path)
                
                # 如果模型存在，进行检测
                if self.model:
                    results = self.model(image)
                    # 保存结果
                    save_dir = os.path.join(os.path.dirname(__file__), 'runs/detect')
                    os.makedirs(save_dir, exist_ok=True)
                    results[0].save(os.path.join(save_dir, 'detected.jpg'))
                    # 获取绘制了检测结果的图像
                    image = results[0].plot()
                
                # 显示图片
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                q_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                self.image_label.setPixmap(QPixmap.fromImage(q_image).scaled(
                    self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"处理图片失败: {str(e)}")
    
    def resizeEvent(self, event):
        # 窗口大小改变时，更新图像显示
        if hasattr(self, 'image_label') and not self.image_label.pixmap().isNull():
            self.image_label.setPixmap(self.image_label.pixmap().scaled(
                self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

if __name__ == "__main__":
    try:
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"程序错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)