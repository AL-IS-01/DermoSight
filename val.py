from ultralytics import YOLOv10
# 多线程添加代码
if __name__ == '__main__':
    # 加载自己训练结束后的模型权重
    model = YOLOv10('/root/autodl-fs/test/runs/detect/train/weights/best.pt') 
    model.val(data='Melanoma.yaml',
              split='test',
              imgsz=640,
              batch=64)
