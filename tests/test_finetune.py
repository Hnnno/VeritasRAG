"""Tests de utilidades de fine-tuning que no requieren GPU."""

from pathlib import Path

import pytest

from finetune_qlora import (
    adapt_sft_config_kwargs,
    alpaca_to_messages,
    archive_existing_checkpoints,
    assistant_only_loss_supported,
    checkpoint_step,
    example_to_messages,
    find_last_checkpoint,
    find_resume_checkpoint,
    generate_synthetic_api_dataset,
    is_usable_training_example,
    list_checkpoints,
    parse_args,
    resolve_attn_implementation,
    validate_training_cli,
)


def test_alpaca_to_messages_con_input():
    messages = alpaca_to_messages(
        {
            "instruction": "Traduce al inglés",
            "input": "Hola mundo",
            "output": "Hello world",
        },
        system_prompt="Eres un traductor.",
    )
    assert messages[0] == {"role": "system", "content": "Eres un traductor."}
    assert messages[1]["role"] == "user"
    assert "Traduce al inglés" in messages[1]["content"]
    assert "Hola mundo" in messages[1]["content"]
    assert messages[2] == {"role": "assistant", "content": "Hello world"}


def test_alpaca_to_messages_sin_input():
    messages = alpaca_to_messages(
        {"instruction": "Di hola", "input": "", "output": "Hola"},
        system_prompt=None,
    )
    assert messages == [
        {"role": "user", "content": "Di hola"},
        {"role": "assistant", "content": "Hola"},
    ]


def test_example_to_messages_respeta_messages():
    original = [
        {"role": "user", "content": "ping"},
        {"role": "assistant", "content": "pong"},
    ]
    assert example_to_messages({"messages": original}) == original


def test_example_to_messages_alpaca():
    messages = example_to_messages(
        {"instruction": "Suma", "input": "2+2", "output": "4"}
    )
    assert messages[-1]["content"] == "4"
    assert all(msg["role"] != "system" for msg in messages)


def test_alpaca_vacio_no_es_usable():
    assert is_usable_training_example(
        {"instruction": "Di hola", "input": "", "output": "   "}
    ) is False
    assert is_usable_training_example(
        {"instruction": "Di hola", "input": "", "output": "Hola"}
    ) is True


def test_dataset_sintetico_usa_messages():
    rows = generate_synthetic_api_dataset()
    assert rows
    assert "messages" in rows[0]
    roles = [msg["role"] for msg in rows[0]["messages"]]
    assert roles == ["system", "user", "assistant"]


def test_checkpoints_se_ordenan_numericamente(tmp_path: Path):
    for name in ("checkpoint-9", "checkpoint-10", "checkpoint-100", "checkpoint-20"):
        (tmp_path / name).mkdir()
    (tmp_path / "not-a-checkpoint").mkdir()

    ordered = [path.name for path in list_checkpoints(tmp_path)]
    assert ordered == [
        "checkpoint-9",
        "checkpoint-10",
        "checkpoint-20",
        "checkpoint-100",
    ]
    last = find_last_checkpoint(tmp_path)
    assert last is not None
    assert Path(last).name == "checkpoint-100"
    assert checkpoint_step("checkpoint-100") == 100


def test_resume_elige_checkpoint_mas_reciente(tmp_path: Path):
    older = tmp_path / "checkpoint-150"
    newer = tmp_path / "checkpoint-50"
    older.mkdir()
    newer.mkdir()
    older_mtime = older.stat().st_mtime
    newer.touch()
    # Garantiza que el checkpoint corto es más reciente aunque el paso sea menor.
    import os
    os.utime(newer, (older_mtime + 10, older_mtime + 10))

    resume_from = find_resume_checkpoint(tmp_path)
    assert resume_from is not None
    assert Path(resume_from).name == "checkpoint-50"


def test_corrida_nueva_archiva_checkpoints_previos(tmp_path: Path):
    (tmp_path / "checkpoint-100").mkdir()
    archived = archive_existing_checkpoints(tmp_path)
    assert archived is not None
    assert not (tmp_path / "checkpoint-100").exists()
    assert (archived / "checkpoint-100").is_dir()
    assert find_last_checkpoint(tmp_path) is None


def test_cli_use_real_data_exige_hf_dataset():
    with pytest.raises(ValueError, match="--hf_dataset"):
        validate_training_cli(True, None)

    with pytest.raises(SystemExit):
        parse_args(["--use_real_data"])

    args = parse_args(["--use_real_data", "--hf_dataset", "tatsu-lab/alpaca"])
    assert args.hf_dataset == "tatsu-lab/alpaca"
    assert args.resume is False
    assert args.trust_remote_code is False
    assert args.attn == "auto"


def test_cli_flags_entrenamiento():
    args = parse_args(
        [
            "--epochs", "5",
            "--learning_rate", "1e-4",
            "--lora_rank", "8",
            "--resume",
            "--attn", "sdpa",
            "--trust_remote_code",
        ]
    )
    assert args.epochs == 5
    assert args.learning_rate == pytest.approx(1e-4)
    assert args.lora_rank == 8
    assert args.resume is True
    assert args.attn == "sdpa"
    assert args.trust_remote_code is True
    assert args.system_prompt is None

    custom = parse_args(["--system_prompt", "Eres un asistente útil."])
    assert custom.system_prompt == "Eres un asistente útil."


def test_attn_auto_fallback_sdpa(monkeypatch):
    monkeypatch.setattr("finetune_qlora.flash_attn_available", lambda: False)
    assert resolve_attn_implementation("auto") == "sdpa"


def test_attn_auto_usa_flash_si_esta(monkeypatch):
    monkeypatch.setattr("finetune_qlora.flash_attn_available", lambda: True)
    assert resolve_attn_implementation("auto") == "flash_attention_2"


def test_adapt_sft_config_api_moderna():
    desired = {
        "output_dir": "./out",
        "logging_dir": "./out/logs",
        "eval_strategy": "steps",
        "max_length": 1024,
        "warmup_ratio": 0.03,
        "assistant_only_loss": True,
        "bf16": True,
    }
    modern_fields = {
        "output_dir",
        "eval_strategy",
        "max_length",
        "warmup_steps",
        "assistant_only_loss",
        "bf16",
    }
    adapted = adapt_sft_config_kwargs(desired, modern_fields)
    assert adapted["eval_strategy"] == "steps"
    assert adapted["max_length"] == 1024
    assert adapted["warmup_steps"] == 0.03
    assert "logging_dir" not in adapted
    assert "warmup_ratio" not in adapted
    assert adapted["assistant_only_loss"] is True


def test_adapt_sft_config_api_antigua():
    desired = {
        "eval_strategy": "steps",
        "max_length": 2048,
        "logging_dir": "./logs",
        "warmup_ratio": 0.03,
    }
    old_fields = {
        "evaluation_strategy",
        "max_seq_length",
        "logging_dir",
        "warmup_ratio",
    }
    adapted = adapt_sft_config_kwargs(desired, old_fields)
    assert adapted["evaluation_strategy"] == "steps"
    assert adapted["max_seq_length"] == 2048
    assert adapted["logging_dir"] == "./logs"
    assert adapted["warmup_ratio"] == 0.03


def test_assistant_only_loss_detecta_marcadores():
    class Tok:
        chat_template = "{% generation %}{{ content }}{% endgeneration %}"

    assert assistant_only_loss_supported(Tok()) is True


def test_assistant_only_loss_no_confunde_generation_prompt():
    class Tok:
        chat_template = "{% if add_generation_prompt %}{{ bos_token }}{% endif %}"

    # add_generation_prompt no equivale a marcadores {% generation %}.
    assert assistant_only_loss_supported(Tok()) is False


def test_assistant_only_loss_sin_trl_ni_marcadores():
    class Tok:
        chat_template = "{{ messages }}"

    # Sin marcadores y sin TRL instalado en CI, debe desactivarse.
    assert assistant_only_loss_supported(Tok()) is False
