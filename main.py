import sys
import torch
import shutil
import os
from pathlib import Path

# Importar configuración local
import settings

# --- BLOQUE DE IMPORTACIÓN ROBUSTO ---
# 1. Verificar que el repositorio existe
if not settings.TREELEARN_REPO_DIR.exists():
    print(f"🛑 ERROR: No encuentro la carpeta del repositorio en: {settings.TREELEARN_REPO_DIR}")
    sys.exit(1)

# 2. Agregar la RAÍZ del repositorio al path
# Esto permite que Python encuentre el paquete 'tree_learn'
sys.path.append(str(settings.TREELEARN_REPO_DIR))

try:
    # --- CORRECCIÓN AQUÍ ---
    # Basado en tu captura, pipeline.py está en tree_learn/util/
    from tree_learn.util.pipeline import run_treelearn_pipeline
    from tree_learn.util import get_config
    print("✅ Módulos de TreeLearn importados correctamente.")
except ImportError as e:
    print("\n🛑 ERROR DE IMPORTACIÓN:")
    print(f"   {e}")
    print("   Intenta ejecutar 'pip install -e .' dentro de la carpeta TreeLearn nuevamente.")
    sys.exit(1)

def run_segmentation():
    print("="*60)
    print("🌲 INICIANDO SEGMENTACIÓN CON TREELEARN")
    print("="*60)

    # 1. Verificar GPU
    if not torch.cuda.is_available():
        print("🛑 ERROR CRÍTICO: No se detecta GPU (CUDA).")
        sys.exit(1)
    else:
        print(f"✅ GPU Detectada: {torch.cuda.get_device_name(0)}")

    # 2. Verificar archivo de configuración
    if not settings.CONFIG_YAML_PATH.exists():
        print(f"🛑 ERROR: No encuentro el archivo de configuración.")
        print(f"   Buscando en: {settings.CONFIG_YAML_PATH}")
        return

    # 3. Buscar archivos .las
    input_dir = settings.INPUT_LAS_DIR
    print(f"📁 Buscando archivos en: {input_dir}")
    
    if not input_dir.exists():
        print(f"🛑 Error: La carpeta de entrada no existe: {input_dir}")
        return

    las_files = list(input_dir.glob("*.las"))
    
    if not las_files:
        print("⚠️ No encontré archivos .las. Asegúrate de copiarlos en 'dataset/als'.")
        return

    # 4. Iterar sobre cada archivo
    for i, las_file in enumerate(las_files):
        print(f"\n[{i+1}/{len(las_files)}] 🌲 Procesando: {las_file.name}...")
        
        try:
            # A. Cargar Configuración
            config = get_config(str(settings.CONFIG_YAML_PATH))
            
            # B. Inyectar Configuración
            config.forest_path = str(las_file)
            config.dataset_test.data_root = str(settings.TEMP_TILES_DIR)
            config.pretrain = str(settings.MODEL_WEIGHTS_PATH)
            
            # Parámetros
            params = settings.CONFIG_ALGORITMO
            config.tile_generation = params["tile_generation"]
            config.sample_generation.stride = params["stride"]
            config.shape_cfg.outer_remove = params["outer_remove"]
            config.save_cfg.save_treewise = params["save_treewise"]
            config.save_cfg.return_type = params["return_type"]

            # C. Ejecutar Pipeline
            run_treelearn_pipeline(config)
            
            print(f"✅ Segmentación finalizada para {las_file.name}")

        except Exception as e:
            print(f"🛑 Falló el procesamiento de {las_file.name}")
            print(f"   Error: {e}")

    print("\n" + "="*60)
    print(f"🎉 PROCESO COMPLETADO")
    
    # Intentar ubicar resultados
    # TreeLearn suele guardar en 'pipeline/results' relativo a donde se ejecuta
    possible_results = Path("pipeline") / "results"
    if possible_results.exists():
        print(f"📂 Resultados encontrados en: {possible_results.absolute()}")

if __name__ == "__main__":
    run_segmentation()