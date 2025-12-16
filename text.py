from ultralytics import YOLOv10
model_yaml_path = "yolov10nCBAM.yaml"
data_yaml_path = "Melanoma.yaml"
if __name__ == '__main__':
    model = YOLOv10(model_yaml_path, data_yaml_path)
    results = model.test(data=data_yaml_path,
                         epochs=100,
                         batch=8,
                         name='exp')