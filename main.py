from PIL import Image
import imagehash
import glob, os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import models
import re

def natural_key(path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r'(\d+)', path)]

files = glob.glob("data/test-duplicate/*.jpg")
files = sorted(files, key=natural_key)
print(len(files))

import torch

print("PyTorch version :", torch.__version__)
print("CUDA (NVIDIA GPU) disponible :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Nom du GPU :", torch.cuda.get_device_name(0))
elif torch.backends.mps.is_available():
    print("GPU Apple Silicon (MPS) détecté et prêt.")
else:
    print("Seul le CPU est détecté. Vérifie l'installation.")




# --- UTILISATION ---
MON_DOSSIER = "data/test-duplicate" 

# Avec DINOv2, l'échelle de similarité est très resserrée car le modèle est hyper précis.
# - 0.95 et + : Images virtuellement identiques ou rafale immédiate.
# - 0.90 à 0.94 : Même scène, même angle, mais léger mouvement ou décalage temporel.
# - 0.85 à 0.89 : Même environnement global, mais les sujets ont changé de pose.
resultats = models.trouver_doublons_dinov2(MON_DOSSIER, seuil_similarite=0.82)

if resultats:
    print(f"\n✨ {len(resultats)} paires de doublons 2.0 trouvées par DINOv2 :")
    print("-" * 50)
    resultats.sort(key=lambda x: x[2], reverse=True)
    
    for img1, img2, score in resultats:
        print(f"Similarité visuelle : {score * 100:.2f}%")
        print(f" -> {img1}")
        print(f" -> {img2}\n")
else:
    print("\nAucun doublon trouvé !")

exit()

seuil = 30
with open("log.log", "w") as f: 
    for i, img1 in enumerate(files) :
        for img2 in files[i+1:] :
            basename1, basename2 = img1.split("/")[-1], img2.split("/")[-1]
            score = models.histogramme_local_difference(img1, img2)
            
            if score[0]<seuil and score[1]<seuil and score[2]<seuil and score[3]<seuil and np.mean(score)<20 :
            
                print(f"{basename1},{basename2},{hash(img1, img2)},{np.mean(score)},{score}" , file=f)
                f.flush()



