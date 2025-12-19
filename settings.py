import os
from pathlib import Path

# --- RUTAS BASE ---
BASE_DIR = Path(__file__).resolve().parent

# Estructura de Datos
DATASET_DIR = BASE_DIR / "dataset"
INPUT_LAS_DIR = DATASET_DIR / "als"

# Resultados
OUTPUT_DIR = BASE_DIR / "results"
TEMP_TILES_DIR = OUTPUT_DIR / "temp_tiles"

# TreeLearn (Ruta a la RAÍZ del repositorio clonado)
# NOTA: Debe apuntar a la carpeta que contiene 'setup.py' y 'configs'
TREELEARN_REPO_DIR = BASE_DIR / "TreeLearn" 

CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
MODEL_WEIGHTS_PATH = CHECKPOINTS_DIR / "model_weights.pth"

# Ruta al archivo de configuración (está en la raíz del repo/configs/...)
CONFIG_YAML_PATH = TREELEARN_REPO_DIR / "configs" / "pipeline" / "pipeline.yaml"

# --- CONFIGURACIÓN DEL ALGORITMO ---
CONFIG_ALGORITMO = {
    "tile_generation": True,
    "stride": 0.5,
    "outer_remove": False,
    "save_treewise": False,
    "return_type": "voxelized_and_filtered"
}

# --- CONFIGURACIÓN DE SISTEMA ---
CUDA_VERSION = "11.8"