"""Tests de cuantización, CLI y fallback offline (sin GPU)."""

from pathlib import Path

import pytest

from quantize_to_gguf import (
    cmake_build_commands,
    crear_modelfile_ollama,
    find_quantize_binary,
    parse_args,
    setup_llama_cpp,
    validate_merged_model_dir,
)


def test_validate_merged_dir_inexistente(tmp_path: Path):
    missing = tmp_path / "no-existe"
    with pytest.raises(FileNotFoundError, match="No se encontró el modelo fusionado"):
        validate_merged_model_dir(missing)


def test_validate_merged_dir_sin_pesos(tmp_path: Path):
    model_dir = tmp_path / "merged"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="No se encontraron pesos"):
        validate_merged_model_dir(model_dir)


def test_validate_merged_dir_con_safetensors(tmp_path: Path):
    model_dir = tmp_path / "merged"
    model_dir.mkdir()
    weights = model_dir / "model.safetensors"
    weights.write_bytes(b"fake-weights")
    found = validate_merged_model_dir(model_dir)
    assert found == [weights]


def test_cli_defaults_alineados_con_finetune():
    args = parse_args([])
    assert args.merged_dir == "./output/merged-model"
    assert args.output_dir == "./output/gguf"
    assert args.quant_types == ["Q4_K_M", "Q8_0"]


def test_cli_quant_types_personalizados():
    args = parse_args(
        [
            "--merged_dir", "./modelo",
            "--output_dir", "./gguf",
            "--quant-types", "Q5_K_M", "Q8_0",
        ]
    )
    assert args.merged_dir == "./modelo"
    assert args.output_dir == "./gguf"
    assert args.quant_types == ["Q5_K_M", "Q8_0"]


def test_find_quantize_binary_en_build_bin(tmp_path: Path):
    binary = tmp_path / "build" / "bin" / "llama-quantize"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    found = find_quantize_binary(tmp_path)
    assert found == binary


def test_find_quantize_binary_en_build_raiz(tmp_path: Path):
    binary = tmp_path / "build" / "llama-quantize"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    found = find_quantize_binary(tmp_path)
    assert found == binary


def test_cmake_usa_target_llama_quantize(tmp_path: Path):
    commands = cmake_build_commands(tmp_path)
    assert commands[0][:3] == ["cmake", "-B", "build"]
    assert "-DCMAKE_BUILD_TYPE=Release" in commands[0]
    assert commands[1][:4] == ["cmake", "--build", "build", "--target"]
    assert "llama-quantize" in commands[1]
    assert "-j" in commands[1]
    assert "make" not in commands[1]


def test_crear_modelfile(tmp_path: Path):
    gguf = tmp_path / "api-specialist-q4_k_m.gguf"
    gguf.write_bytes(b"gguf")
    path = crear_modelfile_ollama(str(gguf), str(tmp_path), "api-specialist")
    content = Path(path).read_text(encoding="utf-8")
    assert path.endswith("Modelfile")
    assert f"FROM {gguf.resolve()}" in content
    assert "PARAMETER temperature 0.1" in content
    assert "SYSTEM" in content


def test_setup_llama_cpp_offline_continua(tmp_path: Path, capsys):
    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir()
    calls = []

    def fake_runner(cmd, description, cwd=None):
        calls.append(cmd)
        if cmd[:2] == ["git", "pull"]:
            return False
        return True

    ok = setup_llama_cpp(str(llama_dir), runner=fake_runner, install_deps=False)
    captured = capsys.readouterr()
    assert ok is True
    assert ["git", "pull", "--ff-only"] in calls
    assert "copia local" in captured.out


def test_setup_llama_cpp_clone_falla(tmp_path: Path):
    llama_dir = tmp_path / "llama.cpp"

    def fake_runner(cmd, description, cwd=None):
        return False

    ok = setup_llama_cpp(str(llama_dir), runner=fake_runner, install_deps=False)
    assert ok is False


def test_setup_llama_cpp_falla_si_pip_falla(tmp_path: Path):
    llama_dir = tmp_path / "llama.cpp"
    llama_dir.mkdir()
    req = llama_dir / "requirements"
    req.mkdir()
    (req / "requirements-convert_hf_to_gguf.txt").write_text("gguf\n", encoding="utf-8")

    def fake_runner(cmd, description, cwd=None):
        if cmd[:2] == ["git", "pull"]:
            return True
        if "pip" in cmd:
            return False
        return True

    ok = setup_llama_cpp(str(llama_dir), runner=fake_runner, install_deps=True)
    assert ok is False
