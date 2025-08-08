from ultralytics import YOLO
import cv2

try:
    model = YOLO("best.pt")
    print("YOLO model loaded successfully!")
except Exception as e:
    print("Error loading model:", e)
    exit(1)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera could not be opened!")
    exit(1)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera.")
            break

        # Run detection, lower confidence threshold if needed
        results = model(frame, conf=0.25)

        # Debug: Print all detected boxes and class names
        boxes = results[0].boxes
        if len(boxes) == 0:
            print("No detections in this frame.")
        else:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.model.names[cls_id] if hasattr(model.model, 'names') else str(cls_id)
                print(f"Detected {class_name} with confidence {conf:.2f}")

        # Annotated result to display
        annotated_frame = results[0].plot()

        # Show the image
        cv2.imshow("Helmet Detection", annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Released camera and closed all windows.")

