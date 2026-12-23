import cv2
import os
import torch
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1

DATASET_PATH = "dataset"
EMBEDDINGS_PATH = "embeddings.pt"

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device}")

mtcnn = MTCNN(keep_all=False, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

embeddings = []
labels = []
label_map = {}
label_id = 0

print("[INFO] Generating FaceNet embeddings...")

for person_name in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person_name

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        # Convert to RGB for MTCNN
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get face embedding directly
        face = mtcnn(img_rgb)
        if face is not None:
            emb = resnet(face.unsqueeze(0).to(device))
            embeddings.append(emb.detach().cpu())
            labels.append(label_id)

    print(f"[INFO] Processed {person_name}")
    label_id += 1

if len(embeddings) > 0:
    embeddings = torch.cat(embeddings)
    labels = torch.tensor(labels)

    torch.save({
        'embeddings': embeddings,
        'labels': labels,
        'label_map': label_map
    }, EMBEDDINGS_PATH)

    print(f"[SUCCESS] Saved {len(embeddings)} embeddings to {EMBEDDINGS_PATH}")
else:
    print("[ERROR] No faces found in dataset!")