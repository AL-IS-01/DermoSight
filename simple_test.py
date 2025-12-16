print("Python测试程序运行中...")
print("Python版本信息:")
import sys
print(sys.version)

try:
    import PyQt5
    print("PyQt5已安装，版本:", PyQt5.__version__)
except ImportError:
    print("PyQt5未安装")

try:
    import cv2
    print("OpenCV已安装，版本:", cv2.__version__)
except ImportError:
    print("OpenCV未安装")

try:
    from ultralytics import YOLOv10
    print("YOLOv10已安装")
except ImportError:
    print("YOLOv10未安装")

print("测试完成")