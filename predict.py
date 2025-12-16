from ultralytics import YOLOv10
import cv2
import os
import argparse

def detect_camera(model, args):
    """摄像头检测功能"""
    cap = cv2.VideoCapture(int(args.source))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
        
        cv2.imshow('YOLOv10 Detection', results[0].plot())
        if args.save:
            os.makedirs(args.save_dir, exist_ok=True)
            timestamp = int(time.time())
            cv2.imwrite(f'{args.save_dir}/camera_{timestamp}.jpg', results[0].plot())
        if cv2.waitKey(1) == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def detect_folder(model, args):
    """文件夹批量检测功能"""
    for filename in os.listdir(args.source):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(args.source, filename)
            model.predict(img_path, save=True, imgsz=args.imgsz, conf=args.conf)

def detect_image(model, args):
    """单张图片检测功能"""
    results = model.predict(args.source, save=args.save, save_dir=args.save_dir, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
    if not args.save:
        cv2.imshow('YOLOv10 Detection', results[0].plot())
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def detect_video(model, args):
    """视频检测功能"""
    cap = cv2.VideoCapture(args.source)
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou)
        
        cv2.imshow('YOLOv10 Detection', results[0].plot())
        if args.save:
            os.makedirs(args.save_dir, exist_ok=True)
            cv2.imwrite(f'{args.save_dir}/frame_{frame_count}.jpg', results[0].plot())
        frame_count += 1
        if cv2.waitKey(1) == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def main():
    # 参数解析
    parser = argparse.ArgumentParser(description='YOLOv10 目标检测')
    parser.add_argument('--source', type=str, default='0', help='')
    parser.add_argument('--model', type=str, default='D:/BaiduNetdiskDownload/yolov10-main/yolov10-main/runs/detect/train5/weights/best.pt', help='yolov10n.pt')
    parser.add_argument('--conf', type=float, default=0.8, help='')
    parser.add_argument('--iou', type=float, default=0.45, help='')
    parser.add_argument('--imgsz', type=int, default=640, help='')
    parser.add_argument('--save', action='store_true', help='save')
    parser.add_argument('--save_dir', type=str, default='runs/detect/predict', help='结果保存目录')
    args = parser.parse_args()

    # 加载模型
    model = YOLOv10(args.model)

    # 处理不同输入源
    if args.source.isdigit():
        detect_camera(model, args)
    elif os.path.isdir(args.source):
        detect_folder(model, args)
    elif os.path.isfile(args.source):
        if args.source.lower().endswith(('.png', '.jpg', '.jpeg')):
            detect_image(model, args)
        elif args.source.lower().endswith(('.mp4', '.avi', '.mov')):
            detect_video(model, args)

if __name__ == '__main__':
    main()