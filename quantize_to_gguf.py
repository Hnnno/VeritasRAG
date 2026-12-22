"""
==============================================================================
Script de Cuantización: Conversión del Modelo Ajustado a Formato GGUF/INT4
==============================================================================
Propósito: Convertir el modelo fusionado (de finetune_qlora.py) a formato GGUF
para su despliegue local eficiente con llama.cpp u Ollama.

Flujo del script:
  1. Verifica que el modelo fusionado existe y tiene pesos
  2. Clona/actualiza el repositorio llama.cpp (con el script de conversión)
  3. Convierte el modelo de formato HuggingFace a GGUF (float16)
  4. Compila llama-quantize con CMake y cuantiza a INT4/INT8
  5. Crea un Modelfile para importar en Ollama (opcional)

Formatos de cuantización disponibles (de menor a mayor calidad/tamaño):
  - Q4_K_M : 4-bit cuantización, balance óptimo calidad/tamaño ← RECOMENDADO
  - Q5_K_M : 5-bit, mayor calidad, ~25% más grande que Q4
  - Q8_0   : 8-bit, casi sin pérdida de calidad, 2x más grande que Q4
  - F16    : float16 sin cuantización, máxima calidad (muy grande)

Requisitos:
  pip install -r requirements.txt
  apt-get install git cmake build-essential  (para compilar llama.cpp)
==============================================================================
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

# ==============================================================================
# SECCIÓN 1: CONFIGURACIÓN DE RUTAS Y PARÁMETROS
# ==============================================================================

MERGED_MODEL_DIR = "./output/merged-model"
GGUF_OUTPUT_DIR = "./output/gguf"
LLAMA_CPP_DIR = "./llama.cpp"
MODEL_NAME = "api-specialist"
QUANTIZATION_TYPES = [
    "Q4_K_M",
    "Q8_0",
]
LLAMA_CPP_GIT_URL = "https://github.com/ggml-org/llama.cpp.git"
CONVERT_REQUIREMENTS = Path("requirements") / "requirements-convert_hf_to_gguf.txt"


# ==============================================================================
# SECCIÓN 2: FUNCIONES AUXILIARES
# ==============================================================================

def run_command(cmd: list, description: str, cwd: str = None) -> bool:
    """
    Ejecuta un comando del sistema y muestra el progreso.

    Returns:
        True si el comando se ejecutó exitosamente, False en caso de error
    """
    print(f"\n>>> {description}")
    print(f"    Comando: {' '.join(cmd)}")

    try:
        subprocess.run(
            cmd,
            cwd=cwd,
            check=True,
            capture_output=False,
            text=True,
        )
        print("    ✓ Completado exitosamente")
        return True
    except subprocess.CalledProcessError as e:
        print(f"    ✗ Error al ejecutar el comando: {e}")
        return False
    except FileNotFoundError as e:
        print(f"    ✗ Comando no encontrado: {e}")
        print("    Asegúrate de tener instaladas las dependencias necesarias.")
        return False


def verificar_dependencias() -> bool:
    """
    Verifica que las herramientas necesarias estén instaladas en el sistema.

    Returns:
        True si todas las dependencias están disponibles
    """
    print("Verificando dependencias del sistema...")
    dependencias = ["git", "python3", "cmake"]
    faltantes = []

    for dep in dependencias:
        if shutil.which(dep) is None:
            faltantes.append(dep)
            print(f"  ✗ {dep}: NO encontrado")
        else:
            print(f"  ✓ {dep}: OK")

    if faltantes:
        print(f"\n⚠️  Dependencias faltantes: {', '.join(faltantes)}")
        print("   Instálalas con:")
        print("   Ubuntu/Debian: sudo apt-get install git cmake build-essential python3-pip")
        print("   macOS: brew install git cmake python3")
        return False

    return True


def find_weight_files(modelo_dir: str | Path) -> list[Path]:
    """Localiza pesos HuggingFace (*.safetensors o *.bin) en el directorio fusionado."""
    root = Path(modelo_dir)
    if not root.is_dir():
        return []
    weight_files = [
        path for path in (list(root.glob("*.safetensors")) + list(root.glob("*.bin")))
        if path.is_file()
    ]
    return sorted(weight_files)


def validate_merged_model_dir(modelo_dir: str | Path) -> list[Path]:
    """
    Comprueba que el directorio fusionado existe y contiene pesos.

    Raises:
        FileNotFoundError: si falta el directorio o los pesos.
    """
    root = Path(modelo_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo fusionado en '{root}'. "
            "Primero ejecuta 'python finetune_qlora.py' para generar el modelo."
        )
    if not root.is_dir():
        raise FileNotFoundError(f"'{root}' no es un directorio de modelo fusionado.")

    weights = find_weight_files(root)
    if not weights:
        raise FileNotFoundError(
            f"No se encontraron pesos del modelo en '{root}'. "
            "Archivos esperados: *.safetensors o *.bin"
        )
    return weights


def quantize_binary_candidates(llama_cpp_dir: str | Path) -> list[Path]:
    """Rutas habituales del binario llama-quantize según versión y plataforma."""
    root = Path(llama_cpp_dir)
    names = ["llama-quantize", "llama-quantize.exe", "quantize", "quantize.exe"]
    relative_dirs = [
        Path("build") / "bin",
        Path("build") / "bin" / "Release",
        Path("build"),
        Path("build") / "Release",
        Path("build") / "tools" / "quantize",
        Path("build") / "tools" / "quantize" / "Release",
        Path("."),
    ]
    candidates: list[Path] = []
    for directory in relative_dirs:
        for name in names:
            candidates.append(root / directory / name)
    return candidates


def find_quantize_binary(llama_cpp_dir: str | Path) -> Path | None:
    """Devuelve el primer binario de cuantización existente, o None."""
    for candidate in quantize_binary_candidates(llama_cpp_dir):
        if candidate.is_file():
            return candidate
    return None


def cmake_build_commands(llama_cpp_dir: str | Path) -> list[list[str]]:
    """Comandos CMake actuales de llama.cpp para construir llama-quantize."""
    return [
        ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"],
        ["cmake", "--build", "build", "--target", "llama-quantize", "-j"],
    ]


def find_conversion_script(llama_cpp_dir: str | Path) -> Path | None:
    """Localiza convert_hf_to_gguf.py en las rutas conocidas de llama.cpp."""
    root = Path(llama_cpp_dir)
    posibles = [
        root / "convert_hf_to_gguf.py",
        root / "convert.py",
        root / "convert" / "convert_hf_to_gguf.py",
    ]
    for ruta in posibles:
        if ruta.is_file():
            return ruta
    return None


def convert_requirements_path(llama_cpp_dir: str | Path) -> Path | None:
    """Ruta al requirements específico de conversión HF→GGUF, si existe."""
    path = Path(llama_cpp_dir) / CONVERT_REQUIREMENTS
    return path if path.is_file() else None


def _package_installed(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


def install_convert_requirements(
    llama_cpp_dir: str | Path,
    runner: Callable[..., bool] = run_command,
) -> bool:
    """
    Instala solo las dependencias de conversión HF→GGUF.

    Evita llama.cpp/requirements.txt completo. Si torch o transformers ya están
    instalados, no se fuerza su reinstalación para no pisar ruedas CUDA ni la
    versión usada en el fine-tuning.
    """
    req_path = convert_requirements_path(llama_cpp_dir)
    if req_path is None:
        print(
            "⚠️  No se encontró requirements/requirements-convert_hf_to_gguf.txt. "
            "Se omite la instalación de dependencias de llama.cpp."
        )
        return True

    cmd = [
        sys.executable, "-m", "pip", "install",
        "-r", str(CONVERT_REQUIREMENTS),
        "-q",
        "--upgrade-strategy", "only-if-needed",
    ]

    # El requirements de conversión fija wheels CPU de torch y un pin de
    # transformers. Si ya hay instalaciones, se conservan.
    constraints: list[str] = []
    if _package_installed("torch"):
        constraints.append("torch")
        print("   Conservando la instalación existente de PyTorch.")
    if _package_installed("transformers"):
        constraints.append("transformers")
        print("   Conservando la instalación existente de transformers.")

    if constraints:
        # Instala el resto de paquetes listados, saltando los ya presentes críticos.
        extra_packages = _safe_convert_packages(req_path, skip=set(constraints))
        if extra_packages:
            cmd = [
                sys.executable, "-m", "pip", "install",
                *extra_packages,
                "-q",
                "--upgrade-strategy", "only-if-needed",
            ]
        else:
            print("   Dependencias de conversión ya satisfechas.")
            return True

    return runner(
        cmd,
        "Instalando dependencias de conversión HF→GGUF",
        cwd=str(llama_cpp_dir),
    )


def _safe_convert_packages(req_path: Path, skip: Iterable[str]) -> list[str]:
    """
    Extrae paquetes instalables del requirements de conversión, omitiendo
    torch/transformers cuando ya están presentes y siguiendo includes relativos.
    """
    skip_names = {name.lower() for name in skip}
    packages: list[str] = []
    seen_files = set()

    def _consume(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen_files or not path.is_file():
            return
        seen_files.add(resolved)
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("-r ") or line.startswith("--requirement"):
                relative = line.split(None, 1)[1].strip()
                _consume((path.parent / relative).resolve())
                continue
            if line.startswith("-"):
                # Omite --extra-index-url de wheels CPU para no desviar pip.
                continue
            pkg_name = (
                line.split(";")[0]
                .split("==")[0]
                .split(">=")[0]
                .split("<=")[0]
                .split("~=")[0]
                .split("!=")[0]
                .split("[")[0]
                .strip()
                .lower()
            )
            if pkg_name in skip_names:
                continue
            packages.append(line.split(";")[0].strip())

    _consume(req_path)
    # Conserva el orden y elimina duplicados.
    unique: list[str] = []
    for pkg in packages:
        if pkg not in unique:
            unique.append(pkg)
    return unique


# ==============================================================================
# SECCIÓN 3: CONFIGURACIÓN DE LLAMA.CPP
# ==============================================================================

def setup_llama_cpp(
    llama_cpp_dir: str = LLAMA_CPP_DIR,
    runner: Callable[..., bool] = run_command,
    install_deps: bool = True,
) -> bool:
    """
    Clona y prepara el repositorio llama.cpp si no existe.

    Si el directorio ya existe y `git pull` falla (modo offline), se emite una
    advertencia y se continúa con la copia local.
    """
    llama_path = Path(llama_cpp_dir)

    if llama_path.exists():
        print(f"\nActualizando llama.cpp en '{llama_cpp_dir}'...")
        success = runner(
            ["git", "pull", "--ff-only"],
            "Actualizando llama.cpp",
            cwd=str(llama_path),
        )
        if not success:
            print(
                "⚠️  No se pudo actualizar llama.cpp (sin red o remoto no disponible). "
                "Se continúa con la copia local existente."
            )
    else:
        print(f"\nClonando llama.cpp en '{llama_cpp_dir}'...")
        success = runner(
            ["git", "clone", LLAMA_CPP_GIT_URL, llama_cpp_dir],
            "Clonando repositorio llama.cpp",
        )
        if not success:
            # Fallback al remoto histórico, que redirige al actual.
            success = runner(
                ["git", "clone", "https://github.com/ggerganov/llama.cpp.git", llama_cpp_dir],
                "Clonando repositorio llama.cpp (espejo histórico)",
            )
        if not success:
            return False

    if install_deps and not install_convert_requirements(llama_path, runner=runner):
        print("✗ No se pudieron instalar las dependencias de conversión HF→GGUF.")
        return False

    return True


def build_llama_quantize(
    llama_cpp_dir: str | Path,
    runner: Callable[..., bool] = run_command,
) -> Path | None:
    """Compila llama-quantize con CMake si el binario aún no existe."""
    existing = find_quantize_binary(llama_cpp_dir)
    if existing:
        return existing

    print("\n⚠️  Binario 'llama-quantize' no encontrado.")
    print("   Compilando llama.cpp con CMake...")

    configure_cmd, build_cmd = cmake_build_commands(llama_cpp_dir)
    configured = runner(
        configure_cmd,
        "Configurando compilación de llama.cpp",
        cwd=str(llama_cpp_dir),
    )
    if not configured:
        print("   ✗ Falló la configuración CMake de llama.cpp.")
        return None

    built = runner(
        build_cmd,
        "Compilando binario llama-quantize",
        cwd=str(llama_cpp_dir),
    )
    if not built:
        print("   ✗ No se pudo compilar llama-quantize.")
        return None

    return find_quantize_binary(llama_cpp_dir)


# ==============================================================================
# SECCIÓN 4: CONVERSIÓN A FORMATO GGUF
# ==============================================================================

def convertir_a_gguf_f16(
    modelo_dir: str,
    output_dir: str,
    nombre_modelo: str,
    llama_cpp_dir: str = LLAMA_CPP_DIR,
) -> str:
    """
    Convierte el modelo de formato HuggingFace a GGUF en float16.

    Returns:
        Ruta al archivo GGUF F16 generado
    """
    os.makedirs(output_dir, exist_ok=True)
    gguf_f16_path = os.path.join(output_dir, f"{nombre_modelo}-f16.gguf")

    conversion_script = find_conversion_script(llama_cpp_dir)
    if conversion_script is None:
        print("✗ Script de conversión no encontrado en llama.cpp")
        print("   Rutas esperadas: convert_hf_to_gguf.py o convert/convert_hf_to_gguf.py")
        sys.exit(1)

    success = run_command(
        [
            sys.executable, str(conversion_script),
            modelo_dir,
            "--outtype", "f16",
            "--outfile", gguf_f16_path,
        ],
        "Convirtiendo modelo HuggingFace a GGUF F16",
    )

    if not success:
        print("\n⚠️  La conversión falló. Verifica que el modelo fusionado está completo.")
        print(f"   Directorio del modelo: {modelo_dir}")
        print("   Contenido esperado: config.json, tokenizer.json, *.safetensors")
        sys.exit(1)

    print(f"   ✓ GGUF F16 generado: {gguf_f16_path}")
    return gguf_f16_path


def cuantizar_gguf(
    gguf_f16_path: str,
    output_dir: str,
    nombre_modelo: str,
    tipos_cuantizacion: list,
    llama_cpp_dir: str = LLAMA_CPP_DIR,
) -> list:
    """
    Cuantiza el modelo GGUF F16 a formatos de menor precisión (Q4, Q8, etc.).

    Returns:
        Lista de rutas a los archivos GGUF cuantizados generados
    """
    quantize_bin = build_llama_quantize(llama_cpp_dir)
    if not quantize_bin:
        print("   ✗ No se encontró ni se pudo compilar llama-quantize.")
        print("   Alternativa: usa 'ollama create' directamente (ver Modelfile).")
        return []

    archivos_generados = []

    for tipo_q in tipos_cuantizacion:
        gguf_output = os.path.join(output_dir, f"{nombre_modelo}-{tipo_q.lower()}.gguf")

        print(f"\nCuantizando a {tipo_q}...")
        print(f"  Entrada:  {gguf_f16_path}")
        print(f"  Salida:   {gguf_output}")

        success = run_command(
            [str(quantize_bin), gguf_f16_path, gguf_output, tipo_q],
            f"Cuantización {tipo_q}",
        )

        if success and os.path.exists(gguf_output):
            tamaño_mb = os.path.getsize(gguf_output) / (1024 * 1024)
            print(f"  ✓ {tipo_q}: {tamaño_mb:.1f} MB")
            archivos_generados.append(gguf_output)
        else:
            print(f"  ✗ Falló la cuantización {tipo_q}")

    return archivos_generados


# ==============================================================================
# SECCIÓN 5: CREACIÓN DEL MODELFILE PARA OLLAMA
# ==============================================================================

def crear_modelfile_ollama(gguf_path: str, output_dir: str, nombre_modelo: str) -> str:
    """
    Genera el Modelfile necesario para importar el modelo en Ollama.

    Returns:
        Ruta al Modelfile generado
    """
    gguf_abs_path = os.path.abspath(gguf_path)

    modelfile_content = f"""# Modelfile para Ollama - Modelo especializado en APIs de e-commerce
# Generado automáticamente por el pipeline de cuantización
#
# INSTRUCCIONES DE USO:
#   1. Importar el modelo:
#      ollama create {nombre_modelo} -f ./Modelfile
#
#   2. Ejecutar el modelo:
#      ollama run {nombre_modelo}
#
#   3. Consultar via API REST:
#      curl http://localhost:11434/api/generate -d '{{
#        "model": "{nombre_modelo}",
#        "prompt": "Crea un pedido urgente para el cliente 99134"
#      }}'

# Ruta al archivo GGUF del modelo cuantizado
FROM {gguf_abs_path}

# --- Parámetros de generación ---
PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 2048
PARAMETER repeat_penalty 1.1
PARAMETER num_predict 512

# --- Instrucción del sistema ---
SYSTEM \"\"\"Eres un asistente especializado en integración de APIs de e-commerce.
Tu tarea es convertir instrucciones en lenguaje natural en llamadas API estructuradas.
Siempre responde con un objeto JSON válido que incluya: endpoint, method, headers y body.
Nunca añadas explicaciones adicionales fuera del JSON.\"\"\"
"""

    os.makedirs(output_dir, exist_ok=True)
    modelfile_path = os.path.join(output_dir, "Modelfile")
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    print(f"\n✓ Modelfile creado en: {modelfile_path}")
    return modelfile_path


# ==============================================================================
# SECCIÓN 6: FUNCIÓN PRINCIPAL DE CUANTIZACIÓN
# ==============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convierte el modelo fusionado a GGUF y lo cuantiza con llama.cpp"
    )
    parser.add_argument(
        "--merged_dir",
        type=str,
        default=MERGED_MODEL_DIR,
        help="Directorio del modelo HuggingFace fusionado (salida de finetune_qlora.py)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=GGUF_OUTPUT_DIR,
        help="Directorio de salida para los archivos GGUF y el Modelfile",
    )
    parser.add_argument(
        "--quant-types",
        nargs="+",
        default=QUANTIZATION_TYPES,
        help="Tipos de cuantización a generar (ej: Q4_K_M Q8_0)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=MODEL_NAME,
        help="Nombre base de los archivos GGUF y del modelo en Ollama",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=str,
        default=LLAMA_CPP_DIR,
        help="Directorio local de llama.cpp (se clona si no existe)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """
    Orquesta el pipeline completo de cuantización.

    Returns:
        0 si se generó al menos un GGUF cuantizado, distinto de 0 en error.
    """
    args = parse_args(argv)
    merged_dir = args.merged_dir
    output_dir = args.output_dir
    quant_types = args.quant_types
    model_name = args.model_name
    llama_cpp_dir = args.llama_cpp_dir

    print("=" * 70)
    print("PIPELINE DE CUANTIZACIÓN: HuggingFace → GGUF (Q4/Q8)")
    print("=" * 70)

    try:
        archivos_modelo = validate_merged_model_dir(merged_dir)
    except FileNotFoundError as exc:
        print(f"\n✗ ERROR: {exc}")
        return 1

    print(f"\n✓ Modelo encontrado: {len(archivos_modelo)} archivo(s) de pesos")
    for archivo in archivos_modelo:
        tamaño = os.path.getsize(archivo) / (1024**3)
        print(f"   - {archivo.name}: {tamaño:.2f} GB")

    if not verificar_dependencias():
        print("\n⚠️  Continuando de todas formas (algunas funciones pueden fallar)...")

    if not setup_llama_cpp(llama_cpp_dir):
        print("\n✗ No se pudo configurar llama.cpp. Abortando.")
        return 1

    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'─'*70}")
    print("PASO 1/3: Conversión a GGUF F16 (formato intermedio)")
    print(f"{'─'*70}")

    gguf_f16_path = convertir_a_gguf_f16(
        merged_dir,
        output_dir,
        model_name,
        llama_cpp_dir=llama_cpp_dir,
    )

    print(f"\n{'─'*70}")
    print(f"PASO 2/3: Cuantización a {quant_types}")
    print(f"{'─'*70}")

    archivos_cuantizados = cuantizar_gguf(
        gguf_f16_path,
        output_dir,
        model_name,
        quant_types,
        llama_cpp_dir=llama_cpp_dir,
    )

    if not archivos_cuantizados:
        print("\n✗ ERROR: No se generó ningún archivo GGUF cuantizado.")
        print("   Revisa la compilación de llama-quantize y los tipos pedidos.")
        return 1

    print(f"\n{'─'*70}")
    print("PASO 3/3: Generando Modelfile para Ollama")
    print(f"{'─'*70}")

    gguf_para_ollama = archivos_cuantizados[0]
    modelfile_path = crear_modelfile_ollama(
        gguf_para_ollama,
        output_dir,
        model_name,
    )

    print("\n" + "=" * 70)
    print("CUANTIZACIÓN COMPLETADA - INSTRUCCIONES DE DESPLIEGUE")
    print("=" * 70)

    print("\n📦 Archivos generados:")
    for archivo in [gguf_f16_path] + archivos_cuantizados + [modelfile_path]:
        if os.path.exists(archivo):
            tamaño = os.path.getsize(archivo) / (1024**2)
            print(f"   ✓ {archivo} ({tamaño:.0f} MB)")

    print("\n🚀 OPCIÓN A: Despliegue con Ollama (MÁS FÁCIL)")
    print("   # Instalar Ollama: https://ollama.ai/download")
    print(f"   ollama create {model_name} -f {modelfile_path}")
    print(f"   ollama run {model_name}")
    print("   # Servidor API automático en: http://localhost:11434")

    print("\n🔧 OPCIÓN B: Despliegue directo con llama.cpp")
    gguf = archivos_cuantizados[0]
    print("   # Servidor HTTP local:")
    print(f"   {llama_cpp_dir}/build/bin/llama-server -m {gguf} --port 8080 -c 2048")
    print("   # Inferencia en consola:")
    print(f"   {llama_cpp_dir}/build/bin/llama-cli -m {gguf} -p 'Tu instrucción aquí'")

    print("\n📊 Para usar con el script de inferencia Python:")
    print("   python local_inference.py")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
