from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# Image path (make sure this file exists)
image_path = "test.jpg"

# Run prediction
results = model(image_path)

# 🔥 Show result (FIXED)
results[0].show()

# 🔥 Save output image
results[0].save("output.jpg")

# 🔥 Print detailed detections
for r in results:
    boxes = r.boxes

    for box in boxes:
        # Bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0]

        # Confidence score
        conf = box.conf[0]

        # Class ID
        cls = int(box.cls[0])

        print(f"Class: {cls}, Confidence: {conf:.2f}, Box: {x1, y1, x2, y2}")