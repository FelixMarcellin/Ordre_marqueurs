# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 11:50:37 2026

@author: felima
"""

import pandas as pd
import pyvista as pv
from pathlib import Path

# --- 1. Charger le CSV ---
csv_path = r"C:\Users\felima\Documents\Python Scripts\AstreFace\ordre_marqueurs\V2 04-2026\visualisation\ordre median\ordre_M4_median.csv"
df = pd.read_csv(csv_path, header=None)

# --- 2. Nettoyage : garder uniquement les points avec un ordre ---
# (suppression des NaN dans la colonne 3)
df[3] = pd.to_numeric(df[3], errors='coerce')  # sécurise si données mixtes
df_filtered = df.dropna(subset=[3])

# --- 3. Extraire les données ---
points = df_filtered[[0, 1, 2]].values
order = df_filtered[3].values

# --- 4. Créer le nuage de points ---
point_cloud = pv.PolyData(points)
point_cloud["order"] = order

# --- 5. Charger le modèle PLY ---
ply_path = Path(r"C:\Users\felima\Documents\Python Scripts\AstreFace\ordre_marqueurs\V2 04-2026\visualisation\modele_3D_ply.ply")
mesh = pv.read(ply_path)

# --- 6. Visualisation ---
plotter = pv.Plotter()

# Ajouter le mesh
plotter.add_mesh(mesh, color="lightgray", opacity=1)

# Ajouter les points + colorbar directement ici
plotter.add_mesh(
    point_cloud,
    scalars="order",
    cmap="coolwarm_r",
    point_size=16,
    render_points_as_spheres=True,
    show_scalar_bar=True,  # IMPORTANT
    scalar_bar_args={
        "title": "Ordre d'activation",
        "vertical": True,
        "title_font_size": 16,
        "label_font_size": 12,
        "position_x": 0.85,  # position à droite
        "position_y": 0.1,
        "width": 0.05,
        "height": 0.8
    }
)

plotter.show()

# --- 7. Debug utile ---
print("Total points :", len(df))
print("Points affichés :", len(df_filtered))
print("Points mesh :", mesh.n_points)

# --- 8. Affichage ---
plotter.show()

# --- 9. Sauvegarde image (optionnel) ---
# plotter.show(screenshot="figure.png")