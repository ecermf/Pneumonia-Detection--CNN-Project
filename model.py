import torch
import torch.nn as nn
import torch.nn.functional as F

# --- CNN MİMARİSİ (KATMAN YAPISI) ---
# Hocanın istediği "Katman oluşturma" kısmı burasıdır.
class PneumoniaCNN(nn.Module):
    def __init__(self):
        super(PneumoniaCNN, self).__init__()
        
        # 1. Katman Bloğu: Özellik Çıkarıcı (Conv -> Relu -> Pool)
        # Giriş: 3 kanal (Renkli resim), Çıkış: 32 filtre
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2) # Resmi yarı yarıya küçült
        
        # 2. Katman Bloğu
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # 3. Katman Bloğu
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Sınıflandırma Katmanları (Karar Verici Kısım)
        # 128 kanal * 18 * 18 piksel (150x150 resim boyutu için hesaplanmıştır)
        self.fc1 = nn.Linear(128 * 18 * 18, 128)
        self.dropout = nn.Dropout(0.5) # Ezberlemeyi önlemek için %50 kapatma
        self.fc2 = nn.Linear(128, 2) # Çıkış: 2 Sınıf (Normal veya Zatürre)

    def forward(self, x):
        # Verinin model içindeki akış sırası
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        x = x.view(-1, 128 * 18 * 18) # Düzleştirme (Flatten)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x