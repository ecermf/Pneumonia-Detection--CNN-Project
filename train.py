import os
# Kütüphane çakışmasını önleyen kod
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from model import PneumoniaCNN
import matplotlib.pyplot as plt

# --- AYARLAR ---
BATCH_SIZE = 32
LEARNING_RATE = 0.0005
EPOCHS = 8 
DATA_PATH = os.path.join('data', 'chest_xray') 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Çalışılan Cihaz: {device} ---")

# --- VERİ ÖN İŞLEME ---
# Eğitim verisi için çoğaltma (Augmentation)
train_transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.RandomRotation(10),     # Hafif döndürme
    transforms.RandomHorizontalFlip(), # Yatay çevirme
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Test verisi için standart işlem
test_transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

print("Veriler yükleniyor...")
train_dir = os.path.join(DATA_PATH, 'train')
test_dir = os.path.join(DATA_PATH, 'test')

try:
    train_data = datasets.ImageFolder(train_dir, transform=train_transform)
    test_data = datasets.ImageFolder(test_dir, transform=test_transform)
except:
    print("HATA: Klasör yolu bulunamadı.")
    exit()

train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

# --- MODEL KURULUMU ---
model = PneumoniaCNN().to(device)

# Dengesiz veri seti için ağırlıklandırma
# Normal (0) sınıfına hata yapılırsa 3 kat ceza verilir
class_weights = torch.tensor([3.0, 1.0]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Grafik için verileri tutacak listeler
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

print("\nEğitim Başlıyor...\n")

for epoch in range(EPOCHS):
    # --- 1. EĞİTİM AŞAMASI ---
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_train_loss = running_loss / len(train_loader)
    epoch_train_acc = 100 * correct / total
    
    # --- 2. TEST (VALIDATION) AŞAMASI ---
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
            
    epoch_test_loss = test_loss / len(test_loader)
    epoch_test_acc = 100 * test_correct / test_total
    
    # Listelere ekle
    train_losses.append(epoch_train_loss)
    test_losses.append(epoch_test_loss)
    train_accuracies.append(epoch_train_acc)
    test_accuracies.append(epoch_test_acc)
    
    print(f"Epoch [{epoch+1}/{EPOCHS}] -> "
          f"Train Acc: %{epoch_train_acc:.1f} | Test Acc: %{epoch_test_acc:.1f}")

# --- KAYDETME VE GRAFİK ---
torch.save(model.state_dict(), 'zaturre_modeli.pth')
print("\nModel kaydedildi.")

# Grafik çizimi
plt.figure(figsize=(10, 5))

# Kayıp (Loss) Grafiği
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Eğitim Kaybı')
plt.plot(test_losses, label='Test Kaybı')
plt.title('Loss Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Başarı (Accuracy) Grafiği
plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Eğitim Başarısı')
plt.plot(test_accuracies, label='Test Başarısı')
plt.title('Accuracy Grafiği')
plt.xlabel('Epoch')
plt.ylabel('Yüzde (%)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('basari_grafigi.png')
print("Grafik 'basari_grafigi.png' olarak kaydedildi.")