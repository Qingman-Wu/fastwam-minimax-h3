import json
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from hydra import compose, initialize_config_dir
import pytest
import yaml
from omegaconf import OmegaConf


_MISSING_MODULE = object()
_evaluator_import_modules = {}


def _install_evaluator_import_stub(name, module):
    _evaluator_import_modules[name] = sys.modules.get(name, _MISSING_MODULE)
    sys.modules[name] = module


if importlib.util.find_spec("robosuite") is None:
    libero_utils = ModuleType("experiments.libero.libero_utils")
    libero_utils.LIBERO_ENV_RESOLUTION = 256
    for name in (
        "get_libero_dummy_action",
        "get_libero_env",
        "get_libero_image",
        "invert_gripper_action",
        "quat2axisangle",
        "save_prediction_video",
        "save_rollout_video",
    ):
        setattr(libero_utils, name, lambda *_args, **_kwargs: None)
    libero_utils.invert_gripper_action = lambda action: action
    _install_evaluator_import_stub("experiments.libero.libero_utils", libero_utils)

    libero_package = ModuleType("libero")
    libero_package.__path__ = []
    libero_subpackage = ModuleType("libero.libero")
    libero_subpackage.__path__ = []
    benchmark_module = ModuleType("libero.libero.benchmark")
    benchmark_module.get_benchmark_dict = lambda: {}
    libero_subpackage.benchmark = benchmark_module
    libero_package.libero = libero_subpackage
    _install_evaluator_import_stub("libero", libero_package)
    _install_evaluator_import_stub("libero.libero", libero_subpackage)
    _install_evaluator_import_stub("libero.libero.benchmark", benchmark_module)

    action_ensembler_module = ModuleType("action_ensembler")
    action_ensembler_module.ActionEnsembler = object
    _install_evaluator_import_stub("action_ensembler", action_ensembler_module)

    fastwam_package = ModuleType("fastwam")
    fastwam_package.__path__ = []
    fastwam_datasets = ModuleType("fastwam.datasets")
    fastwam_datasets.__path__ = []
    fastwam_lerobot = ModuleType("fastwam.datasets.lerobot")
    fastwam_lerobot.__path__ = []
    fastwam_processors = ModuleType("fastwam.datasets.lerobot.processors")
    fastwam_processors.__path__ = []
    fastwam_lerobot_utils = ModuleType("fastwam.datasets.lerobot.utils")
    fastwam_lerobot_utils.__path__ = []
    fastwam_utils = ModuleType("fastwam.utils")
    fastwam_utils.__path__ = []
    processor_module = ModuleType(
        "fastwam.datasets.lerobot.processors.fastwam_processor"
    )
    processor_module.FastWAMProcessor = object
    normalizer_module = ModuleType("fastwam.datasets.lerobot.utils.normalizer")
    normalizer_module.load_dataset_stats_from_json = lambda _path: {}
    pytorch_utils_module = ModuleType("fastwam.utils.pytorch_utils")
    pytorch_utils_module.set_global_seed = lambda *_args, **_kwargs: None
    dataset_module = ModuleType("fastwam.datasets.lerobot.robot_video_dataset")
    dataset_module.DEFAULT_PROMPT = "{task}"
    for module_name, module in {
        "fastwam": fastwam_package,
        "fastwam.datasets": fastwam_datasets,
        "fastwam.datasets.lerobot": fastwam_lerobot,
        "fastwam.datasets.lerobot.processors": fastwam_processors,
        "fastwam.datasets.lerobot.utils": fastwam_lerobot_utils,
        "fastwam.utils": fastwam_utils,
        "fastwam.datasets.lerobot.processors.fastwam_processor": processor_module,
        "fastwam.datasets.lerobot.utils.normalizer": normalizer_module,
        "fastwam.utils.pytorch_utils": pytorch_utils_module,
        "fastwam.datasets.lerobot.robot_video_dataset": dataset_module,
    }.items():
        _install_evaluator_import_stub(module_name, module)

try:
    from experiments.libero import eval_libero_single as eval_single
finally:
    for module_name, previous in reversed(_evaluator_import_modules.items()):
        if previous is _MISSING_MODULE:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous

from experiments.libero.h3_eval_contract import validate_task_result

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


class RecordingInferActionModel:
    torch_dtype = torch.float32

    def __init__(self):
        self.last_kwargs = None

    def infer_action(self, **kwargs):
        self.last_kwargs = kwargs
        return {"action": torch.zeros(32, 7)}


def test_libero_action_prediction_passes_22_frames_to_scheme_b(monkeypatch):
    cfg = _scheme_b_cfg()
    cfg.EVALUATION.update(
        {
            "negative_prompt": "",
            "text_cfg_scale": 1.0,
            "sigma_shift": None,
            "rand_device": "cpu",
            "tiled": False,
            "visualize_future_video": False,
        }
    )
    model = RecordingInferActionModel()

    def fake_model_input(*_args, **_kwargs):
        return (
            torch.zeros(1, 3, 224, 448),
            torch.zeros(1, 8),
            {"image": np.zeros((224, 224, 3), dtype=np.uint8)},
        )

    monkeypatch.setattr(eval_single, "_obs_to_model_input", fake_model_input)
    monkeypatch.setattr(
        eval_single,
        "_denormalize_action",
        lambda action, _processor: action.unsqueeze(0).numpy(),
    )
    eval_single._predict_action_chunk(
        obs={}, task_description="pick up the object", model=model,
        processor=object(), cfg=cfg, action_horizon=32,
        input_w=448, input_h=224, model_device="cpu",
    )
    assert model.last_kwargs["num_video_frames"] == 22
    assert model.last_kwargs["action_horizon"] == 32


def test_evaluator_frame_count_uses_explicit_value_when_ratio_is_none():
    assert eval_single._get_num_video_frames(_scheme_b_cfg()) == 22


class CheckpointRecordingModel:
    torch_dtype = torch.float32

    def __init__(self):
        self.load_calls = []
        self.eval_calls = 0
        self.to_calls = 0

    def load_checkpoint(self, path):
        self.load_calls.append(path)

    def eval(self):
        self.eval_calls += 1
        return self

    def to(self, *_args, **_kwargs):
        self.to_calls += 1
        raise AssertionError("whole-model .to() must not be used")


class ProcessorFake:
    def eval(self):
        return self

    def set_normalizer_from_stats(self, _stats):
        return None


def test_load_eval_runtime_preflights_then_strictly_loads_without_model_movement(
    monkeypatch, tmp_path
):
    checkpoint = tmp_path / "scheme_b.pt"
    checkpoint.write_bytes(b"checkpoint")
    stats = tmp_path / "dataset_stats.json"
    stats.write_text("{}", encoding="utf-8")
    cfg = _scheme_b_cfg()
    cfg.update(
        {
            "ckpt": str(checkpoint), "mixed_precision": "no", "gpu_id": 0,
            "model": {"text_encoder_device": "cuda:0"},
            "data": {"train": {
                "processor": {"_target_": "ignored"}, "video_size": [224, 448],
                "num_frames": 33, "num_video_frames": 22,
                "action_video_freq_ratio": None,
            }},
        }
    )
    cfg.EVALUATION.update(
        {
            "device": "cuda:1", "dataset_stats_path": str(stats),
            "expected_checkpoint_sha256": "a" * 64,
            "expected_dataset_stats_sha256": "b" * 64,
            "env_num": 1,
        }
    )
    model = CheckpointRecordingModel()
    processor = ProcessorFake()
    instances = iter([model, processor])
    events = []
    monkeypatch.setattr(eval_single, "PartialState", SimpleNamespace)
    monkeypatch.setattr(eval_single, "set_global_seed", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        eval_single,
        "verify_artifact",
        lambda path, digest, label: events.append(("verify", Path(path), digest, label)),
    )
    monkeypatch.setattr(
        eval_single,
        "inspect_scheme_b_checkpoint",
        lambda path: events.append(("inspect", Path(path))) or {"schema_version": 4},
    )
    monkeypatch.setattr(eval_single, "load_dataset_stats_from_json", lambda _path: {})

    def instantiate(*_args, **_kwargs):
        instance = next(instances)
        events.append(("instantiate", instance))
        return instance

    monkeypatch.setattr(eval_single, "instantiate", instantiate)
    runtime = eval_single.load_eval_runtime(cfg)
    assert runtime.checkpoint_metadata == {"schema_version": 4}
    assert events[:4] == [
        ("verify", checkpoint.resolve(), "a" * 64, "checkpoint"),
        ("verify", stats.resolve(), "b" * 64, "dataset stats"),
        ("inspect", checkpoint.resolve()),
        ("instantiate", model),
    ]
    assert model.load_calls == [str(checkpoint.resolve())]
    assert model.eval_calls == 1
    assert model.to_calls == 0
    assert runtime.num_video_frames == 22


@pytest.mark.parametrize(
    ("dotted_key", "value", "match"),
    [
        ("EVALUATION.action_horizon", 31, "32 actions"),
        ("model.text_encoder_device", "cuda:1", "local cuda:0"),
        ("EVALUATION.device", "cuda:0", "local cuda:0"),
    ],
)
def test_load_eval_runtime_rejects_invalid_geometry_or_device_mapping_before_io(
    dotted_key, value, match
):
    cfg = _scheme_b_cfg()
    cfg.update(
        {
            "ckpt": "/missing/checkpoint.pt",
            "model": {"text_encoder_device": "cuda:0"},
        }
    )
    cfg.EVALUATION.update(
        {
            "device": "cuda:1",
            "env_num": 1,
            "dataset_stats_path": "/missing/dataset_stats.json",
        }
    )
    OmegaConf.update(cfg, dotted_key, value, merge=False)

    with pytest.raises(ValueError, match=match):
        eval_single.load_eval_runtime(cfg)


class CloseTrackingEnv:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


def test_run_single_task_closes_environment_on_success(monkeypatch):
    cfg = _scheme_b_cfg()
    cfg.EVALUATION.num_trials = 0
    env = CloseTrackingEnv()
    monkeypatch.setattr(eval_single, "get_libero_env", lambda *_args: (env, "task"))
    eval_single.run_single_task(
        None, [], None, None, cfg, Path("."), Path("."),
        action_horizon=1, input_w=1, input_h=1, model_device="cpu",
    )
    assert env.closed == 1


def test_run_single_task_closes_environment_on_exception(monkeypatch):
    cfg = _scheme_b_cfg()
    cfg.EVALUATION.num_trials = 1
    env = CloseTrackingEnv()
    monkeypatch.setattr(eval_single, "get_libero_env", lambda *_args: (env, "task"))
    def fail(*_args, **_kwargs):
        raise RuntimeError("episode failure")

    monkeypatch.setattr(eval_single, "run_single_episode", fail)
    with pytest.raises(RuntimeError, match="episode failure"):
        eval_single.run_single_task(
            None, ["state-0"], None, None, cfg, Path("."), Path("."),
            action_horizon=1, input_w=1, input_h=1, model_device="cpu",
        )
    assert env.closed == 1


def test_episode_does_not_read_action_video_ratio_when_visualization_is_disabled(
    monkeypatch,
):
    cfg = _scheme_b_cfg()
    cfg.EVALUATION.update(
        {
            "task_suite_name": "libero_spatial",
            "num_steps_wait": 0,
            "replan_steps": 10,
            "visualize_future_video": False,
            "use_action_ensembler": False,
        }
    )

    class OneStepEnv:
        def reset(self):
            return None

        def set_init_state(self, _initial_state):
            return {}

        def step(self, _action):
            return {}, 0.0, True, {}

    monkeypatch.setattr(
        eval_single,
        "_predict_action_chunk",
        lambda *_args, **_kwargs: (
            np.zeros((32, 7), dtype=np.float32),
            {"image": np.zeros((2, 2, 3), dtype=np.uint8)},
            None,
        ),
    )

    success, _images, predicted_clips, psnr = eval_single.run_single_episode(
        OneStepEnv(),
        "state-0",
        "task",
        model=object(),
        processor=object(),
        cfg=cfg,
        episode_idx=0,
        action_horizon=32,
        input_w=448,
        input_h=224,
        model_device="cpu",
    )

    assert success is True
    assert predicted_clips == []
    assert psnr is None


def test_single_task_records_episode_duration_and_cuda_memory(monkeypatch, tmp_path):
    cfg = _scheme_b_cfg()
    cfg.EVALUATION.update(
        {
            "task_id": 0,
            "num_trials": 2,
            "visualize_future_video": False,
        }
    )
    outcomes = iter([True, False])
    times = iter([10.0, 11.25, 20.0, 22.5])
    snapshots = iter(
        [
            {"cuda:0": {"allocated_bytes": 100}},
            {"cuda:0": {"allocated_bytes": 110}},
        ]
    )
    monkeypatch.setattr(eval_single.time, "time", lambda: next(times))
    monkeypatch.setattr(
        eval_single,
        "run_single_episode",
        lambda *_args, **_kwargs: (next(outcomes), [], [], None),
    )
    monkeypatch.setattr(eval_single, "_cuda_memory_snapshot", lambda: next(snapshots))
    monkeypatch.setattr(eval_single, "save_rollout_video", lambda *_args, **_kwargs: None)

    results = eval_single._run_single_task_with_env(
        env=object(),
        task_description="task",
        initial_states=["state-0", "state-1"],
        model=object(),
        processor=object(),
        cfg=cfg,
        video_dir=tmp_path,
        predicted_video_dir=tmp_path,
        action_horizon=32,
        input_w=448,
        input_h=224,
        model_device="cuda:1",
    )

    assert results["episode_metrics"] == [
        {
            "episode_idx": 0,
            "success": True,
            "duration_seconds": 1.25,
            "cuda_memory_after": {"cuda:0": {"allocated_bytes": 100}},
        },
        {
            "episode_idx": 1,
            "success": False,
            "duration_seconds": 2.5,
            "cuda_memory_after": {"cuda:0": {"allocated_bytes": 110}},
        },
    ]


def test_cuda_memory_snapshot_records_current_and_peak_for_each_visible_gpu(monkeypatch):
    monkeypatch.setattr(eval_single.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(eval_single.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(eval_single.torch.cuda, "memory_allocated", lambda idx: 100 + idx)
    monkeypatch.setattr(eval_single.torch.cuda, "memory_reserved", lambda idx: 200 + idx)
    monkeypatch.setattr(eval_single.torch.cuda, "max_memory_allocated", lambda idx: 300 + idx)
    monkeypatch.setattr(eval_single.torch.cuda, "max_memory_reserved", lambda idx: 400 + idx)

    assert eval_single._cuda_memory_snapshot() == {
        "cuda:0": {
            "allocated_bytes": 100,
            "reserved_bytes": 200,
            "peak_allocated_bytes": 300,
            "peak_reserved_bytes": 400,
        },
        "cuda:1": {
            "allocated_bytes": 101,
            "reserved_bytes": 201,
            "peak_allocated_bytes": 301,
            "peak_reserved_bytes": 401,
        },
    }


def test_evaluate_libero_task_writes_contract_validated_result(monkeypatch, tmp_path):
    cfg = _scheme_b_cfg()
    cfg.update(
        {
            "gpu_id": 0, "model": {"text_encoder_device": "cuda:0"},
            "WORKER": {"run_contract_sha256": "a" * 64},
        }
    )
    cfg.EVALUATION.update(
        {
            "task_suite_name": "libero_10", "task_id": 0, "num_trials": 2,
            "output_dir": str(tmp_path), "visualize_future_video": False,
        }
    )

    class FakeSuite:
        def get_task(self, _task_id):
            return object()

        def get_task_init_states(self, _task_id):
            return ["state-0", "state-1"]

    output_file = tmp_path / "result.json"
    observed_states = []

    def run_task(**kwargs):
        assert not output_file.exists()
        observed_states.extend(kwargs["initial_states"])
        return {
            "task_description": "task", "successes": 1,
            "success_episodes": [0], "failure_episodes": [1],
        }

    monkeypatch.setattr(eval_single.benchmark, "get_benchmark_dict", lambda: {"libero_10": FakeSuite})
    monkeypatch.setattr(eval_single, "run_single_task", run_task)
    runtime = eval_single.EvalRuntime(
        model=object(), processor=object(), action_horizon=32, input_w=448, input_h=224,
        model_device="cuda:1", dataset_stats_path=tmp_path / "stats.json",
        checkpoint_path=tmp_path / "checkpoint.pt", model_load_duration=0.1,
        num_video_frames=22, checkpoint_metadata={"schema_version": 4},
    )
    output = eval_single.evaluate_libero_task(
        runtime, cfg, "libero_10", 0, (0, 1), output_file=output_file
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    validate_task_result(
        payload, suite="libero_10", task_id=0, expected_trials=2,
        expected_contract_sha256="a" * 64,
    )
    assert payload["task_protocol"]["num_video_frames"] == 22
    assert payload["physical_gpu_pair"] == [0, 1]
    assert observed_states == ["state-0", "state-1"]
    assert list(tmp_path.glob("*.tmp")) == []
