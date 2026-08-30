import torch
import yaml
from pathlib import Path
from omegaconf import OmegaConf

from experiments.libero.eval_runtime_utils import (
    atomic_write_json,
    build_task_protocol,
    prepare_model_for_eval,
    select_official_initial_states,
    validate_h3_local_device_mapping,
)


class IntentionallySplitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.main_weight = torch.nn.Parameter(torch.ones(1))

    def to(self, *args, **kwargs):
        raise AssertionError("whole-model .to() would collapse the Qwen/H3 device split")


def test_prepare_model_for_eval_preserves_an_existing_split_device_layout():
    model = IntentionallySplitModel()
    model.train()

    prepared = prepare_model_for_eval(model)

    assert prepared is model
    assert prepared.training is False


def test_validate_h3_local_device_mapping_requires_qwen_zero_and_h3_one():
    assert validate_h3_local_device_mapping("cuda:0", "cuda:1") == (
        "cuda:0",
        "cuda:1",
    )

    for qwen_device, h3_device in (
        ("cuda:1", "cuda:0"),
        ("cuda:0", "cuda:0"),
        ("cpu", "cuda:1"),
    ):
        try:
            validate_h3_local_device_mapping(qwen_device, h3_device)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"invalid mapping unexpectedly accepted: {qwen_device}, {h3_device}"
            )


def test_h3_closed_loop_config_freezes_the_approved_device_and_action_protocol():
    repo_root = Path(__file__).resolve().parents[3]
    config_path = repo_root / "configs" / "sim_libero_h3_closed_loop.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["model"] == {
        "load_text_encoder": True,
        "load_vae": True,
        "text_encoder_device": "cuda:0",
        "skip_dit_load_from_pretrain": True,
        "action_dit_pretrained_path": None,
    }
    assert config["EVALUATION"]["device"] == "cuda:1"
    assert config["EVALUATION"]["action_horizon"] == 32
    assert config["EVALUATION"]["replan_steps"] == 10
    assert config["EVALUATION"]["num_steps_wait"] == 30
    assert config["EVALUATION"]["binarize_gripper"] is True


def test_atomic_write_json_publishes_only_a_complete_result(tmp_path: Path):
    output = tmp_path / "suite" / "task3_results.json"

    atomic_write_json(output, {"successes": 2, "episodes": [0, 1, 2]})

    assert yaml.safe_load(output.read_text(encoding="utf-8")) == {
        "successes": 2,
        "episodes": [0, 1, 2],
    }
    assert list(output.parent.glob("*.tmp")) == []


def test_select_official_initial_states_never_repeats_missing_states():
    states = ["state-0", "state-1", "state-2"]

    assert select_official_initial_states(states, trials=2) == ["state-0", "state-1"]

    for insufficient in ([], ["state-0"]):
        try:
            select_official_initial_states(insufficient, trials=2)
        except ValueError as error:
            assert "official init states" in str(error)
        else:
            raise AssertionError("insufficient official init states were repeated")


def test_build_task_protocol_records_the_executed_closed_loop_settings():
    config = OmegaConf.create(
        {
            "seed": 42,
            "EVALUATION": {
                "num_steps_wait": 30,
                "replan_steps": 10,
                "action_horizon": 32,
                "num_inference_steps": 10,
                "binarize_gripper": True,
                "use_action_ensembler": False,
            },
            "data": {
                "train": {"num_frames": 33, "action_video_freq_ratio": 8}
            },
        }
    )

    assert build_task_protocol(config, "libero_10") == {
        "seed": 42,
        "num_steps_wait": 30,
        "replan_steps": 10,
        "max_steps": 700,
        "action_horizon": 32,
        "num_inference_steps": 10,
        "binarize_gripper": True,
        "use_action_ensembler": False,
        "num_video_frames": 5,
    }
