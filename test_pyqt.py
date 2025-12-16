import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget

class TestWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("测试程序")
        self.setGeometry(100, 100, 400, 300)
        
        # 创建中央部件和布局
        central_widget = QWidget()
        layout = QVBoxLayout(central_widget)
        
        # 添加标签和按钮
        label = QLabel("PyQt5测试程序")
        label.setAlignment(Qt.AlignCenter)
        button = QPushButton("点击测试")
        button.clicked.connect(self.on_button_clicked)
        
        layout.addWidget(label)
        layout.addWidget(button)
        
        self.setCentralWidget(central_widget)
    
    def on_button_clicked(self):
        print("按钮被点击了!")

if __name__ == "__main__":
    try:
        app = QApplication(sys.argv)
        window = TestWindow()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()
        input("按回车键退出...")
        sys.exit(1)