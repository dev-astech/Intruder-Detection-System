import cv2
import os
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

DATASET_PATH = "dataset"
EMBEDDINGS_PATH = "embeddings.pt"

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

if not os.path.exists(EMBEDDINGS_PATH):
    print(f"[ERROR] {EMBEDDINGS_PATH} not found. Run train_faces.py first.")
    exit(1)

# Load known embeddings
data = torch.load(EMBEDDINGS_PATH)
known_embeddings = data['embeddings'].to(device)
known_labels = data['labels'].to(device)
label_map = data['label_map']

mtcnn = MTCNN(keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

y_true = []
y_pred = []

for label_id, person_name in label_map.items():
    person_path = os.path.join(DATASET_PATH, person_name)
    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face = mtcnn(img_rgb)
        
        if face is not None:
            emb = resnet(face.unsqueeze(0).to(device))
            
            # Find closest matching embedding
            dists = torch.cdist(emb, known_embeddings)
            min_dist_idx = torch.argmin(dists).item()
            pred_label = known_labels[min_dist_idx].item()
            
            y_true.append(label_id)
            y_pred.append(pred_label)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

if len(y_true) == 0:
    print("[ERROR] No faces evaluated.")
    exit(1)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)

print("\n--- MODEL EVALUATION ---")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")

cm = confusion_matrix(y_true, y_pred)
print("\n--- Confusion Matrix ---")
print(cm)

print("\n--- Per-class accuracy ---")
for label_id, name in label_map.items():
    idx = np.where(y_true == label_id)[0]
    if len(idx) == 0:
        continue
    acc = np.mean(y_pred[idx] == label_id)
    print(f"{name}: {acc:.4f}")