import cv2
import json
import os
from ultralytics import YOLO

def main():
    model_path = "yolo11n.pt"
    video_path = "yolo input.mp4"
    output_path = "processed_output.mp4"
    json_path = "detections_log.json"

    # COCO Class IDs for vehicles: 2: car, 3: motorcycle, 5: bus, 7: truck
    vehicle_classes = [2, 3, 5, 7]
    conf_threshold = 0.25

    print(f"Loading YOLO model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"Opening video {video_path}...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video {video_path}. Please check the file path.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps != fps:
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    col_width = width // 4
    
    detections_log = {}
    frame_idx = 0

    print("Processing video frame-by-frame. This may take a moment...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run inference
        results = model(frame, verbose=False)
        result = results[0]

        counts = {"1": 0, "2": 0, "3": 0, "4": 0}

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes.data:
                x1, y1, x2, y2, conf, cls = box.tolist()
                
                # Filter for standard vehicles with high confidence
                if int(cls) in vehicle_classes and conf > conf_threshold:
                    center_x = (x1 + x2) / 2.0
                    
                    # Determine which of the 4 regions the vehicle center falls into
                    if center_x < col_width:
                        region = "1"
                    elif center_x < 2 * col_width:
                        region = "2"
                    elif center_x < 3 * col_width:
                        region = "3"
                    else:
                        region = "4"
                        
                    counts[region] += 1
                    
                    # Annotate bounding box
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    label = f"{model.names[int(cls)]} {conf:.2f}"
                    cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Draw vertical lines separating regions
        for i in range(1, 4):
            x_line = i * col_width
            cv2.line(frame, (x_line, 0), (x_line, height), (255, 0, 0), 2)
            
        # Display the live counts at the top of the frame
        y_text = 40
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"Reg 1: {counts['1']}", (10, y_text), font, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Reg 2: {counts['2']}", (col_width + 10, y_text), font, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Reg 3: {counts['3']}", (2 * col_width + 10, y_text), font, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Reg 4: {counts['4']}", (3 * col_width + 10, y_text), font, 1, (255, 255, 255), 2)

        out.write(frame)
        detections_log[frame_idx] = counts
        frame_idx += 1

    cap.release()
    out.release()

    # Save detections log
    with open(json_path, 'w') as f:
        json.dump(detections_log, f, indent=4)
        
    print(f"\nProcessing complete!")
    print(f"- Annotated video saved to: {output_path}")
    print(f"- Detections log saved to: {json_path}")

if __name__ == "__main__":
    main()
