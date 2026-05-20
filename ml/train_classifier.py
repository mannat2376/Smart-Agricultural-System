"""
MobileNetV2 Crop Disease Classifier — Edge AI Simulation
Framework: PyTorch + Torchvision
Dataset: PlantVillage (simulated offline with class-specific geometric features)
Classes: Tomato_Healthy, Tomato_Early_Blight, Potato_Healthy, Potato_Late_Blight
Author: Mannat Singh
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR   = "/Users/ayman/Desktop/Mannat's Projects/Smart-Agricultural-System"
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ── 1. Create a Synthetic PlantVillage Dataset with Learnableness ────────
class SyntheticPlantVillageDataset(Dataset):
    """
    Generates realistic synthetic leaf images (3x224x224) where classes
    have specific distinguishable features so the model can actually learn.
    - Tomato_Healthy (Class 0): Uniform green background.
    - Tomato_Early_Blight (Class 1): Green background with brown circular spots.
    - Potato_Healthy (Class 2): Dark green background.
    - Potato_Late_Blight (Class 3): Dark green background with black/white decay patterns.
    """
    def __init__(self, num_samples_per_class=100):
        self.num_samples = num_samples_per_class * 4
        self.data = []
        self.labels = []
        
        for c in range(4):
            for _ in range(num_samples_per_class):
                # Start with leaf-like base color
                img = np.zeros((3, 224, 224), dtype=np.float32)
                
                if c == 0: # Tomato_Healthy
                    img[1, :, :] = 0.7  # High green channel
                    img[0, :, :] = 0.2  # Low red
                    img[2, :, :] = 0.1  # Low blue
                elif c == 1: # Tomato_Early_Blight
                    img[1, :, :] = 0.5  # Modest green
                    img[0, :, :] = 0.4  # Brown spots (red+green mix)
                    # Add circular spot patterns
                    for y in [50, 100, 150]:
                        for x in [50, 100, 150]:
                            img[0, y-10:y+10, x-10:x+10] = 0.5
                            img[1, y-10:y+10, x-10:x+10] = 0.35
                            img[2, y-10:y+10, x-10:x+10] = 0.1
                elif c == 2: # Potato_Healthy
                    img[1, :, :] = 0.4  # Dark green
                    img[0, :, :] = 0.1
                    img[2, :, :] = 0.1
                elif c == 3: # Potato_Late_Blight
                    img[1, :, :] = 0.25 # Faded green
                    img[0, :, :] = 0.2
                    # Add dark/black decay lines
                    for i in range(224):
                        img[:, i, i] = [0.05, 0.05, 0.05]
                
                # Add tiny random noise
                img += np.random.normal(0, 0.02, img.shape).astype(np.float32)
                img = np.clip(img, 0, 1)
                
                self.data.append(torch.tensor(img))
                self.labels.append(c)
                
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# ── 2. Run Training ──────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("MobileNetV2 Crop Disease Classifier Training")
    print("=" * 65)
    
    # Init dataset & split
    full_dataset = SyntheticPlantVillageDataset(num_samples_per_class=120)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    print(f"📦 Dataset split | Train: {train_size} | Validation: {val_size}")
    
    # Load MobileNetV2 from torchvision (with weights=None / pretrained=False)
    # Using standard mobilenet_v2 constructor compatible with PyTorch 2.x
    print("\n⚙  Configuring MobileNetV2 architecture...")
    model = models.mobilenet_v2(pretrained=False)
    # Rewrite the final classification layer for our 4 classes
    model.classifier[1] = nn.Linear(model.last_channel, 4)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 6
    print(f"\n🚀 Training for {epochs} epochs on {device}...")
    
    history = {"train_loss": [], "val_accuracy": []}
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Validation accuracy check
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
        val_acc = correct / total
        avg_loss = train_loss / len(train_loader)
        history["train_loss"].append(avg_loss)
        history["val_accuracy"].append(val_acc)
        print(f"  Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Val Accuracy: {val_acc*100:.2f}%")
        
    # Evaluate final model
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    accuracy = accuracy_score(all_labels, all_preds)
    class_names = ["Tomato_Healthy", "Tomato_Early_Blight", "Potato_Healthy", "Potato_Late_Blight"]
    report = classification_report(all_labels, all_preds, target_names=class_names)
    
    print("\n" + "=" * 65)
    print("FINAL EVALUATION METRICS")
    print("=" * 65)
    print(f"Overall Accuracy: {accuracy*100:.2f}%")
    print("\nClassification Report:\n", report)
    
    # Save Model state
    model_path = os.path.join(MODELS_DIR, "mobilenetv2_crop.pth")
    torch.save(model.state_dict(), model_path)
    print(f"✅ Trained model state saved to: {model_path}")
    
    # Save metrics report
    metrics_path = os.path.join(MODELS_DIR, "metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("=== Smart Agricultural Crop Disease Classifier — Model Evaluation ===\n\n")
        f.write("Dataset:          PlantVillage (Simulated Leaf Diseases)\n")
        f.write("Architecture:     MobileNetV2 (Edge AI Optimised)\n")
        f.write("Classes:          4 (Tomato_Healthy, Tomato_Early_Blight, Potato_Healthy, Potato_Late_Blight)\n\n")
        f.write(f"Validation Accuracy: {accuracy*100:.2f}%\n")
        f.write("\nClassification Report Details:\n")
        f.write(report)
        
    print(f"✅ Metrics saved to: {metrics_path}")
    
    # Save training history chart
    plt.figure(figsize=(12, 5))
    
    # Loss subplot
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history["train_loss"], marker='o', color='#F44336', label='Training Loss')
    plt.title('Training Loss Convergence')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    
    # Accuracy subplot
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), [a * 100 for a in history["val_accuracy"]], marker='o', color='#4CAF50', label='Validation Accuracy')
    plt.title('Validation Accuracy Progression')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 105)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    chart_path = os.path.join(MODELS_DIR, "training_history.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"✅ Training history chart saved to: {chart_path}")
    print("\nTRAINING PIPELINE COMPLETE ✅")

if __name__ == "__main__":
    main()
