from PIL import Image
import imagehash
import glob, os
import cv2
import numpy as np
import matplotlib.pyplot as plt



def color_hist(img1_path, img2_path):

    def calculer_histogramme(image_path):
        
        img = cv2.imread(image_path)
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Calcule : [Canal H, Canal S], [Bins H, Bins S], [Plages]
        hist = cv2.calcHist([hsv], [0, 1], None, [180, 256], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist
    

    h1 = calculer_histogramme(img1_path)
    h2 = calculer_histogramme(img2_path)
    
    score = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
    return score




def color_hist_edge(img1_path, img2_path, grid=(2, 2)):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    hsv1 = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)

    h_bins = 180
    s_bins = 256

    h, w = hsv1.shape[:2]
    gh, gw = grid

    cell_h = h // gh
    cell_w = w // gw

    differences = []

    for i in range(gh):
        for j in range(gw):

            cell1 = hsv1[
                i*cell_h:(i+1)*cell_h,
                j*cell_w:(j+1)*cell_w
            ]

            cell2 = hsv2[
                i*cell_h:(i+1)*cell_h,
                j*cell_w:(j+1)*cell_w
            ]

            hist1 = cv2.calcHist(
                [cell1],
                [0, 1],
                None,
                [h_bins, s_bins],
                [0, 180, 0, 256]
            )

            hist2 = cv2.calcHist(
                [cell2],
                [0, 1],
                None,
                [h_bins, s_bins],
                [0, 180, 0, 256]
            )

            cv2.normalize(hist1, hist1, 0, 1, cv2.NORM_MINMAX)
            cv2.normalize(hist2, hist2, 0, 1, cv2.NORM_MINMAX)

            # distance locale (Chi-square)
            diff = 0.5 * np.sum(
                (hist1 - hist2) ** 2 / (hist1 + hist2 + 1e-10)
            )

            differences.append(diff)

    return differences


def phash(img1, img2) : 
    hash1 = imagehash.phash(Image.open(img1))
    hash2 = imagehash.phash(Image.open(img2))
    return hash1 - hash2


import os
import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
from scipy.spatial.distance import cosine


# 1. DÉTECTION DU MATÉRIEL (La ligne magique)
# On choisit "cuda" si NVIDIA, "mps" si Mac, ou "cpu" en dernier recours
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"🚀 Matériel utilisé pour l'IA : {device}")

def charger_dinov2():
    nom_modele = "facebook/dinov2-small"
    processeur = AutoImageProcessor.from_pretrained(nom_modele)
    modele = AutoModel.from_pretrained(nom_modele)
    
    # 2. ENVOYER LE MODÈLE SUR LE GPU
    modele = modele.to(device)
    modele.eval() 
    
    return processeur, modele

def extraire_vecteurs_dinov2(dossier, processeur, modele):
    vecteurs = {}
    formats_valides = ('.png', '.jpg', '.jpeg', '.webp')

    for nom_fichier in os.listdir(dossier):
        if nom_fichier.lower().endswith(formats_valides):
            chemin = os.path.join(dossier, nom_fichier)
            try:
                img = Image.open(chemin).convert('RGB')
                
                # Le processeur crée les tenseurs (tableaux mathématiques)
                inputs = processeur(images=img, return_tensors="pt")
                
                # 3. ENVOYER LES IMAGES SUR LE GPU (Crucial !)
                # On déplace les données vers la carte graphique avant de les analyser
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = modele(**inputs)
                    
                    # 4. RAMENER LES RÉSULTATS SUR LE CPU (cpu().numpy())
                    # SciPy a besoin que le vecteur final soit sur le CPU pour le calcul
                    vecteur = outputs.last_hidden_state[0, 0, :].cpu().numpy()
                    vecteurs[chemin] = vecteur
                    
            except Exception as e:
                print(f"Erreur avec {nom_fichier} : {e}")
                
    return vecteurs


def trouver_doublons_dinov2(dossier, seuil_similarite=0.92):
    """Compare les vecteurs DINOv2."""
    processeur, modele = charger_dinov2()
    vecteurs = extraire_vecteurs_dinov2(dossier, processeur, modele)
    chemins = list(vecteurs.keys())
    doublons = []

    print("Calcul des similarités mathématiques...")
    
    for i in range(len(chemins)):
        for j in range(i + 1, len(chemins)):
            img1 = chemins[i]
            img2 = chemins[j]
            
            similarite = 1 - cosine(vecteurs[img1], vecteurs[img2])
            
            if similarite >= seuil_similarite:
                doublons.append((img1, img2, similarite))
                
    return doublons

