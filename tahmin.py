import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import torch
import torch.nn as nn
# ... diğer kodlar aşağıda devam eder ...
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from model import PneumoniaCNN
from tkinter import Tk
from tkinter.filedialog import askopenfilename
import os

# 1. Modeli Yükle (Eğittiğimiz beyin dosyasını geri çağırıyoruz)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PneumoniaCNN()

# Model dosyasını yükle
try:
    if os.path.exists('zaturre_modeli.pth'):
        model.load_state_dict(torch.load('zaturre_modeli.pth', map_location=device))
        print("✅ Model başarıyla yüklendi!")
    else:
        print("❌ HATA: 'zaturre_modeli.pth' bulunamadı. Önce train.py'yi çalıştırıp modeli eğitmelisin!")
        exit()
except Exception as e:
    print(f"Model yüklenirken hata oluştu: {e}")
    exit()

model.to(device)
model.eval() # Modeli test moduna al (öğrenmeyi kapat)

# 2. Resim Seçtirme Penceresi
print("Lütfen açılan pencereden bir röntgen resmi seçin...")
root = Tk()
root.withdraw() # Ana pencereyi gizle
root.attributes('-topmost', True) # Pencereyi en öne getir
filename = askopenfilename(title="Test Edilecek Resmi Seç", filetypes=[("Resim Dosyaları", "*.jpeg;*.jpg;*.png")])

if not filename:
    print("Resim seçilmedi, çıkış yapılıyor.")
    exit()

# 3. Resmi İşle
transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

try:
    image = Image.open(filename).convert('RGB') # Resmi aç
    img_tensor = transform(image).unsqueeze(0).to(device) # Modele uygun hale getir

    # 4. Tahmin Yap
    with torch.no_grad():
        outputs = model(img_tensor)
        # Olasılıkları hesapla (Softmax)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        
        # Zatürre olma ihtimalini al (Index 1 = Pneumonia)
        normal_orani = probs[0][0].item() * 100
        zaturre_orani = probs[0][1].item() * 100

    # 5. Sonucu Göster (Grafikli)
    sonuc_metni = f"Zatürre İhtimali: %{zaturre_orani:.2f}\nNormal İhtimali: %{normal_orani:.2f}"
    print("\n" + "-"*30)
    print(sonuc_metni)
    print("-"*30)

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    if zaturre_orani > 50:
        plt.title(f"SONUÇ: ZATÜRRE (PNEUMONIA)\n%{zaturre_orani:.1f} İhtimalle", color='red', fontsize=14, fontweight='bold')
    else:
        plt.title(f"SONUÇ: NORMAL (SAĞLIKLI)\n%{normal_orani:.1f} İhtimalle", color='green', fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.show()

except Exception as e:
    print(f"Hata oluştu: {e}")