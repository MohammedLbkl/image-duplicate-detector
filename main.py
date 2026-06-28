import glob
import numpy as np
import models
import re
import torch
import time
import sys


print("PyTorch version :", torch.__version__)
print("CUDA (NVIDIA GPU) :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
elif torch.backends.mps.is_available():
    print("GPU Apple Silicon (MPS).")
else:
    print("CPU.")



MON_DOSSIER = "data/test-duplicate" 
MON_DOSSIER = sys.argv[1] 

start = time.time()

resultats = models.trouver_doublons_dinov2(MON_DOSSIER, seuil_similarite=0.82)

end = time.time()

print(f"Temps de réponse : {end - start:.2f} secondes")

with open("log.log", "w") as f :
    if resultats:
        print(f"{len(resultats)} images_duplicates find by DINOv2 :", file=f)
        print("-" * 50, file=f)
        print("", file=f)
        resultats.sort(key=lambda x: x[2], reverse=True)
        
        for img1, img2, score in resultats:
            print(f"Similarité score : {score * 100:.2f}%", file=f)
            print(f" -> {img1}", file=f)
            print(f" -> {img2}\n", file=f)
    else:
        print("duplication not find.", file=f)

exit()

"""

def natural_key(path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r'(\d+)', path)]

files = glob.glob("data/test-duplicate/*.jpg")
files = sorted(files, key=natural_key)
print(len(files))


seuil = 30
with open("log.log", "w") as f: 
    for i, img1 in enumerate(files) :
        for img2 in files[i+1:] :
            basename1, basename2 = img1.split("/")[-1], img2.split("/")[-1]
            score = models.histogramme_local_difference(img1, img2)
            
            if score[0]<seuil and score[1]<seuil and score[2]<seuil and score[3]<seuil and np.mean(score)<20 :
            
                print(f"{basename1},{basename2},{hash(img1, img2)},{np.mean(score)},{score}" , file=f)
                f.flush()
"""


