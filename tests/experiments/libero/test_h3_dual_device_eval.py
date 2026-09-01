import json
from pathlib import Path

from hydra import compose, initialize_config_dir
import pytest
import yaml
from omegaconf import OmegaConf

from experiments.libero.eval_runtime_utils import (
    atomic_write_json,
    build_task_protocol,
    get_scheme_b_num_video_frames,
    prepare_model_for_eval,
    select_official_initial_states,
    validate_h3_local_device_mapping,
)


class RecordingModel:
    def __init__(self):
        self.eval_calls = 0
        self.to_calls = 0

    def eval(self):
        self.eval_calls += 1
        return self

    def to(self, *_args, **_kwargs):
        self.to_calls += 1
        return self


def _scheme_b_cfg():
    return OmegaConf.create(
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
                "train": {
                    "num_frames": 33,
                    "num_video_frames": 22,
                    "action_video_freq_ratio": None,
                }
            },
        }
    )


def test_scheme_b_protocol_uses_explicit_22_frames():
    cfg = _scheme_b_cfg()
    assert get_scheme_b_num_video_frames(cfg) == 22
    assert build_task_protocol(cfg, "libero_10") == {
        "seed": 42,
        "num_steps_wait": 30,
        "replan_steps": 10,
        "max_steps": 700,
        "action_horizon": 32,
        "num_inference_steps": 10,
        "binarize_gripper": True,
        "use_action_ensembler": False,
        "num_video_frames": 22,
    }


def test_scheme_b_protocol_rejects_non_22_frame_geometry():
    cfg = _scheme_b_cfg()
    cfg.data.train.num_video_frames = 5
    with pytest.raises(ValueError, match="22 video frames"):
        get_scheme_b_num_video_frames(cfg)


def test_prepare_model_for_eval_preserves_dual_device_placement():
    model = RecordingModel()
    assert prepare_model_for_eval(model) is model
    assert model.eval_calls == 1
    assert model.to_calls == 0


def test_scheme_b_config_freezes_model_and_protocol_fields():
    root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(
        (root / "configs/sim_libero_h3_scheme_b_closed_loop.yaml").read_text()
    )
    assert config["model"] == {
        "load_text_encoder": True,
        "load_vae": True,
        "text_encoder_device": "cuda:0",
        "use_gradient_checkpointing": False,
        "gradient_checkpointing_blocks": 0,
    }
    assert config["EVALUATION"]["device"] == "cuda:1"
    assert config["EVALUATION"]["action_horizon"] == 32
    assert config["EVALUATION"]["replan_steps"] == 10
    assert config["EVALUATION"]["expected_checkpoint_sha256"] is None
    assert config["MULTIRUN"]["gpu_pairs"] == [[0, 1]]


def test_scheme_b_composed_config_is_scheme_b_only_and_launchable():
    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        config = compose(config_name="sim_libero_h3_scheme_b_closed_loop")

    assert config.model._target_ == "fastwam.runtime.create_fastwam_h3"
    assert config.data.train.num_video_frames == 22
    assert config.data.train.action_video_freq_ratio is None
    assert "skip_dit_load_from_pretrain" not in config.model
    assert "action_dit_pretrained_path" not in config.model
    assert config.ckpt is None
    assert config.gpu_id == 0
    assert config.EVALUATION.task_suite_name == "libero_spatial"
    assert config.EVALUATION.task_id == 0
    assert config.EVALUATION.env_num == 1
    assert config.EVALUATION.num_trials == 50
    assert list(config.MULTIRUN.task_suite_names) == [
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
    ]
    assert config.MULTIRUN.tasks_per_suite == 10
    assert config.MULTIRUN.gpu_pairs == [[0, 1]]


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
        with pytest.raises(ValueError):
            validate_h3_local_device_mapping(qwen_device, h3_device)


def test_atomic_write_json_publishes_only_a_complete_result(tmp_path: Path):
    output = tmp_path / "suite" / "task3_results.json"

    atomic_write_json(output, {"successes": 2, "episodes": [0, 1, 2]})

    assert json.loads(output.read_text(encoding="utf-8")) == {
        "successes": 2,
        "episodes": [0, 1, 2],
    }
    assert list(output.parent.glob("*.tmp")) == []


def test_select_official_initial_states_never_repeats_missing_states():
    states = ["state-0", "state-1", "state-2"]

    assert select_official_initial_states(states, trials=2) == [
        "state-0",
        "state-1",
    ]

    for insufficient in ([], ["state-0"]):
        with pytest.raises(ValueError, match="official init states"):
            select_official_initial_states(insufficient, trials=2)


def test_build_task_protocol_rejects_unknown_suite():
    with pytest.raises(ValueError, match="Unknown LIBERO suite"):
        build_task_protocol(_scheme_b_cfg(), "unknown")
