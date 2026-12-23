import cv2
import serial
import time
import os
import csv
from datetime import datetime
import torch
import numpy as np
from ultralytics import YOLO
from facenet_pytorch import MTCNN, InceptionResnetV1

# 🔌 Arduino connection
try:
    arduino = serial.Serial("COM3", 9600, timeout=1)
    time.sleep(2)
    print("Connected to Arduino on COM3")
except Exception as e:
    print(f"Failed to connect to Arduino: {e}")
    arduino = None

# 📝 Logging Setup
LOG_DIR = "intruder_logs"
CSV_FILE = os.path.join(LOG_DIR, "intruder_log.csv")

if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Date_Time", "Track_ID", "Distance_cm", "Image_Path"])

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Models
print("Loading Models...")
yolo_model = YOLO("yolov8n.pt")
mtcnn = MTCNN(keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

try:
    data = torch.load("embeddings.pt")
    known_embeddings = data['embeddings'].to(device)
    known_labels = data['labels'].to(device)
    label_map = data['label_map']
    print("Loaded face embeddings.")
except Exception as e:
    print(f"Warning: Failed to load embeddings.pt ({e}). Run gui.py to train first.")
    known_embeddings = None
    known_labels = None
    label_map = {}

cap = cv2.VideoCapture(0)

# State Management for Tracker
person_states = {}
last_logged_time = {} # track_id -> timestamp

# Sensor State
pir_state = 1
distance_cm = 999
last_motion_time = time.time()
sleep_mode = False

while True:
    # 📡 Read Hardware Sensors from Arduino
    if arduino and arduino.in_waiting > 0:
        try:
            line = arduino.readline().decode('utf-8').strip()
            if "," in line:
                parts = line.split(",")
                pir_state = int(parts[0])
                distance_cm = int(parts[1])
                
                if pir_state == 1:
                    last_motion_time = time.time()
        except:
            pass

    # 💤 SLEEP MODE LOGIC
    # If no motion for 10 seconds, pause AI to save power and prevent heating
    if time.time() - last_motion_time > 10:
        if not sleep_mode:
            print("[INFO] No motion detected. Entering sleep mode to save power...")
            sleep_mode = True
        
        # Display a sleep screen instead of camera feed
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blank, "SYSTEM SLEEPING", (170, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.putText(blank, "WAITING FOR PIR SENSOR MOTION...", (80, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.imshow("Intruder Tracking", blank)
        
        # Grab frames to keep buffer empty, but DO NOT run YOLO/FaceNet
        cap.read()
        
        if cv2.waitKey(100) & 0xFF == 27:
            break
        continue
    else:
        if sleep_mode:
            print("[INFO] Motion detected! Waking up AI...")
            sleep_mode = False
            # Clear old states when waking up
            person_states.clear()
            last_logged_time.clear()

    # 📷 ACTIVE TRACKING MODE
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    
    # Use YOLO tracking instead of just inference
    results = yolo_model.track(frame, persist=True, verbose=False)

    max_prob = 0
    target_center = None
    intruders_to_log = [] # List of tuples: (track_id, prob)

    for r in results:
        # If no objects are tracked, boxes is None or empty
        if r.boxes is None or len(r.boxes) == 0:
            continue
            
        for box in r.boxes:
            if int(box.cls[0]) != 0: # Only process persons
                continue

            # Skip if tracker hasn't assigned an ID yet
            if box.id is None:
                continue
                
            track_id = int(box.id[0])
            
            # Initialize new person state
            if track_id not in person_states:
                person_states[track_id] = {'prob': 0.5, 'name': 'Scanning...'}

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Ensure coordinates are within bounds
            h, w, _ = frame.shape
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                continue

            person = frame[y1:y2, x1:x2]

            # Convert BGR to RGB for MTCNN
            person_rgb = cv2.cvtColor(person, cv2.COLOR_BGR2RGB)
            
            # Detect face in the person crop with safety checks
            if person_rgb.shape[0] < 20 or person_rgb.shape[1] < 20:
                face = None
            else:
                try:
                    face = mtcnn(person_rgb)
                except Exception:
                    face = None

            if face is not None and known_embeddings is not None:
                # Get embedding
                emb = resnet(face.unsqueeze(0).to(device))
                
                # Compare distance
                dists = torch.cdist(emb, known_embeddings)
                min_dist, min_dist_idx = torch.min(dists, dim=1)
                
                dist_val = min_dist.item()
                
                if dist_val < 0.8:
                    label_id = known_labels[min_dist_idx].item()
                    name = label_map.get(label_id, "Unknown")
                    person_states[track_id]['name'] = name
                    # Face is recognized, sharply decrease probability towards 0
                    person_states[track_id]['prob'] = max(0.0, person_states[track_id]['prob'] - 0.20)
                else:
                    person_states[track_id]['name'] = "Intruder"
                    # Face is seen but unknown, sharply increase probability
                    person_states[track_id]['prob'] = min(1.0, person_states[track_id]['prob'] + 0.20)
            else:
                # No face seen, slowly increase suspicion towards 85%
                person_states[track_id]['prob'] = min(0.85, person_states[track_id]['prob'] + 0.05)

            # Retrieve current smoothed state
            name = person_states[track_id]['name']
            prob = person_states[track_id]['prob']

            # center of person
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            if prob > max_prob:
                max_prob = prob
                if prob >= 0.8: # Only target if probability exceeds 80% threshold
                    target_center = (center_x, center_y)

            # Mark for logging if probability is high
            if prob >= 0.8:
                intruders_to_log.append(track_id)

            color = (0,255,0) if prob < 0.5 else ((0,255,255) if prob < 0.8 else (0,0,255))
            
            # Draw tracking ID
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

            cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2)
            cv2.circle(frame, (center_x, center_y), 5, (255,255,0), -1)

            cv2.putText(frame, f"{name} {prob:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

    # 📏 Draw Ultrasonic Distance
    cv2.putText(frame, f"Distance: {distance_cm} cm", (10, 460), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 100, 100), 2)

    # 📝 LOG INTRUDERS
    current_time = time.time()
    for t_id in intruders_to_log:
        # Check cooldown (5 seconds per tracked ID)
        if t_id not in last_logged_time or (current_time - last_logged_time[t_id] > 5):
            # Generate filename
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"intruder_id{t_id}_{timestamp_str}.jpg"
            filepath = os.path.join(LOG_DIR, filename)
            
            # Save Photo (saves frame WITH bounding boxes and distances so there's evidence)
            cv2.imwrite(filepath, frame)
            
            # Log to CSV
            readable_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([readable_time, t_id, distance_cm, filepath])
            
            print(f"[ALERT] Logged Intruder ID {t_id} at {distance_cm}cm -> Saved to {filepath}")
            last_logged_time[t_id] = current_time

    # 🎯 SEND TO ARDUINO
    if target_center and arduino:
        x, y = target_center
        data_str = f"{x},{y}\n"
        arduino.write(data_str.encode())

    cv2.imshow("Intruder Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
if arduino:
    arduino.close()
cv2.destroyAllWindows()