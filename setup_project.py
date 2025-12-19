import os
import sys
import subprocess
import requests
import settings  # Importamos tu configuración

def run_command(cmd):
    try:
        print(f"Ejecutando: {cmd}")
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError:
        print(f"🛑 Error ejecutando: {cmd}")
        sys.exit(1)

def download_weights():
    url = "https://data.goettingen-research-online.de/api/access/datafile/:persistentId?persistentId=doi:10.25625/VPMPID/1JMEQV"
    dest = settings.MODEL_WEIGHTS_PATH
    
    if dest.exists():
        print(f"✓ Modelo ya existe en: {dest}")
        return

    print(f"⬇️ Descargando modelo a {dest}...")
    settings.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(dest, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print("✓ Descarga completada.")
    except Exception as e:
        print(f"🛑 Error descargando el modelo: {e}")

def setup():
    print("=== CONFIGURANDO PROYECTO TREELEAN (LOCAL) ===")
    
    # 1. Crear directorios
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    settings.TEMP_TILES_DIR.mkdir(parents=True, exist_ok=True)
    
    # 2. Clonar Repo
    if not settings.TREELEARN_REPO_DIR.exists():
        print("📦 Clonando repositorio TreeLearn...")
        # Usamos str() y comillas para asegurar que la ruta sea válida
        repo_path = str(settings.TREELEARN_REPO_DIR)
        run_command(f'git clone https://github.com/ecker-lab/TreeLearn.git "{repo_path}"')
        
        # Instalar paquete interno en modo editable
        print("🔧 Instalando paquete TreeLearn...")
        
        # CORRECCIÓN CRÍTICA:
        # Usamos sys.executable para llamar al pip de ESTE entorno virtual específicamente.
        python_exe = sys.executable
        
        # El comando final será algo como: "c:/.../python.exe" -m pip install -e "..."
        run_command(f'"{python_exe}" -m pip install -e "{repo_path}" --no-deps')
    else:
        print("✓ Repositorio ya clonado.")
        
        # Intentamos instalar de nuevo por si falló la vez anterior
        print("🔧 Verificando instalación del paquete...")
        python_exe = sys.executable
        repo_path = str(settings.TREELEARN_REPO_DIR)
        run_command(f'"{python_exe}" -m pip install -e "{repo_path}" --no-deps')

    # 3. Descargar Pesos
    download_weights()
    
    print("\n✅ INSTALACIÓN FINALIZADA.")
    print(f"Copia tus archivos .las en: {settings.INPUT_LAS_DIR}")

if __name__ == "__main__":
    setup()