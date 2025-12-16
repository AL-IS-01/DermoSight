from ultralytics import YOLOv10
# 多线程添加代码
if __name__ == '__main__':
    # 加载预训练模型
    model = YOLOv10('yolov10nCBAM.yaml')
    model = YOLOv10('yolov10n.pt')

    # 训练模型
    model.train(data='Melanoma.yaml',
                epochs=100,
                batch=8,
                imgsz=640,
                device=0,
                workers=0)