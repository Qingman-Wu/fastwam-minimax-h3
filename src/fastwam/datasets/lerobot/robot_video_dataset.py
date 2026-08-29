import hashlib
import os
from collections import Counter
from typing import Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from ..h3_condition_cache import (
    collate_h3_condition_samples,
    load_h3_condition_cache,
)
from ..h3_vae_cache import load_h3_vae_cache
from ..padding import (
    fetch_unpadded_temporal_sample_with_index,
    validate_replacement_rate,
)
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def build_video_sample_indices(
    *,
    num_frames: int,
    action_video_freq_ratio: Optional[int],
    num_video_frames: Optional[int],
) -> list[int]:
    """Build either the legacy strided or an explicit uniform RGB timeline."""

    num_frames = int(num_frames)
    if num_frames < 2:
        raise ValueError(f"num_frames must be at least 2, got {num_frames}")
    if (action_video_freq_ratio is None) == (num_video_frames is None):
        raise ValueError(
            "Set exactly one of action_video_freq_ratio or num_video_frames"
        )
    if num_video_frames is not None:
        num_video_frames = int(num_video_frames)
        if not 2 <= num_video_frames <= num_frames:
            raise ValueError(
                "num_video_frames must be between 2 and num_frames, got "
                f"{num_video_frames} and {num_frames}"
            )
        denominator = num_video_frames - 1
        indices = [
            round(index * (num_frames - 1) / denominator)
            for index in range(num_video_frames)
        ]
        if len(indices) != len(set(indices)):
            raise ValueError("num_video_frames produced duplicate RGB indices")
        return indices

    action_video_freq_ratio = int(action_video_freq_ratio)
    if action_video_freq_ratio < 1:
        raise ValueError("action_video_freq_ratio must be positive")
    if (num_frames - 1) % action_video_freq_ratio:
        raise ValueError(
            "num_frames-1 must be divisible by action_video_freq_ratio, got "
            f"{num_frames - 1} and {action_video_freq_ratio}"
        )
    if ((num_frames - 1) // action_video_freq_ratio) % 4:
        raise ValueError(
            "video transitions must be divisible by 4 for Wan tokenization, got "
            f"{(num_frames - 1) // action_video_freq_ratio}"
        )
    return list(range(0, num_frames, action_video_freq_ratio))

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        h3_condition_cache_dir=None,
        h3_vae_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: Optional[int] = 1,
        num_video_frames: Optional[int] = None,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        max_replacement_rate: float = 0.001,
        replacement_rate_warmup: int = 1000,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
    ):
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        self.num_video_frames = num_video_frames
        self.video_sample_indices = build_video_sample_indices(
            num_frames=num_frames,
            action_video_freq_ratio=action_video_freq_ratio,
            num_video_frames=num_video_frames,
        )

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.h3_condition_cache_dir = h3_condition_cache_dir
        self.h3_vae_cache_dir = h3_vae_cache_dir
        if (
            self.text_embedding_cache_dir is not None
            and self.h3_condition_cache_dir is not None
        ):
            raise ValueError(
                "Legacy Wan text cache and native H3 first-frame cache are "
                "mutually exclusive"
            )
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.max_replacement_rate = float(max_replacement_rate)
        self.replacement_rate_warmup = int(replacement_rate_warmup)
        if not 0.0 <= self.max_replacement_rate <= 1.0:
            raise ValueError("`max_replacement_rate` must be between 0 and 1")
        if self.replacement_rate_warmup < 1:
            raise ValueError("`replacement_rate_warmup` must be positive")
        self.sample_attempt_count = 0
        self.replacement_count = 0
        self.replacement_exception_types = Counter()
        self.strict_requested_sample_count = 0
        self.strict_resolved_sample_count = 0
        self.padding_remap_count = 0
        self.strict_lower_fetch_error_count = 0
        self.padding_remap_records = []
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    os.makedirs(work_dir, exist_ok=True)
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)
        
    def __len__(self):
        return len(self.lerobot_dataset)

    def _fetch_temporal_sample(self, idx, *, strict_lower_fetch: bool):
        if strict_lower_fetch:
            self.strict_requested_sample_count += 1

        lower_fetch = (
            self.lerobot_dataset.get_strict
            if strict_lower_fetch
            else self.lerobot_dataset.__getitem__
        )

        def fetch(sample_index):
            try:
                return lower_fetch(sample_index)
            except Exception:
                if strict_lower_fetch:
                    self.strict_lower_fetch_error_count += 1
                raise

        if self.skip_padding_as_possible:
            retry_rng = np.random.default_rng(int(idx))
            sample, resolved_index = fetch_unpadded_temporal_sample_with_index(
                fetch,
                initial_index=idx,
                dataset_size=len(self.lerobot_dataset),
                max_retries=self.max_padding_retry,
                random_index=lambda size: int(retry_rng.integers(size)),
            )
        else:
            sample = fetch(idx)
            resolved_index = int(idx)
        if strict_lower_fetch:
            self.strict_resolved_sample_count += 1
            if resolved_index != int(idx):
                self.padding_remap_count += 1
                if len(self.padding_remap_records) < 20:
                    self.padding_remap_records.append(
                        {
                            "requested_index": int(idx),
                            "resolved_index": int(resolved_index),
                            "reason": "temporal_padding",
                        }
                    )
        return sample, resolved_index

    def _get(self, idx, *, strict_lower_fetch: bool = False):
        sample, _ = self._fetch_temporal_sample(
            idx,
            strict_lower_fetch=strict_lower_fetch,
        )
        
        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if (
            self.action_video_freq_ratio is not None
            and action.shape[0] % (video.shape[1] - 1) != 0
        ):
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if "action_dim_is_pad" in sample:
            data["action_dim_is_pad"] = sample["action_dim_is_pad"]
        if "proprio_dim_is_pad" in sample:
            data["proprio_dim_is_pad"] = sample["proprio_dim_is_pad"]
        if self.text_embedding_cache_dir is not None:
            context, context_mask = self._get_cached_text_context(instruction)
            # Keep the legacy Wan2.2 cache behavior unchanged for non-H3 runs.
            context[~context_mask] = 0.0
            context_mask = torch.ones_like(context_mask)
            data["context"] = context
            data["context_mask"] = context_mask
        if self.h3_condition_cache_dir is not None:
            data.update(
                load_h3_condition_cache(
                    self.h3_condition_cache_dir,
                    first_frame=video[:, 0],
                    instruction=instruction,
                )
            )
        if self.h3_vae_cache_dir is not None:
            data.update(
                load_h3_vae_cache(self.h3_vae_cache_dir, video=video)
            )
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def get_strict(self, idx):
        """Apply production padding remap without exception substitution."""

        return self._get(idx, strict_lower_fetch=True)

    def _record_replacement(self, error: Exception):
        self.replacement_count += 1
        self.replacement_exception_types[type(error).__name__] += 1
        summary = dict(self.replacement_exception_types.most_common())
        try:
            replacement_rate = validate_replacement_rate(
                replacement_count=self.replacement_count,
                sample_attempt_count=self.sample_attempt_count,
                max_replacement_rate=self.max_replacement_rate,
                replacement_rate_warmup=self.replacement_rate_warmup,
                exception_types=summary,
            )
        except RuntimeError as safety_error:
            raise safety_error from error
        if self.replacement_count == 1 or self.replacement_count % 10 == 0:
            logger.warning(
                "Dataset replacements=%d/%d (%.4f%%), exceptions=%s",
                self.replacement_count,
                self.sample_attempt_count,
                replacement_rate * 100.0,
                summary,
            )

    def __getitem__(self, idx):
        self.sample_attempt_count += 1
        try:
            data = self._get(idx)
        except FileNotFoundError:
            # A cache miss is a deterministic artifact error, not a corrupt
            # sample. Random substitution only hides incomplete cache jobs.
            raise
        except Exception as e:
            self._record_replacement(e)
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            # trace back
            print(traceback.format_exc())
            random_idx = int(np.random.default_rng(int(idx)).integers(len(self)))
            data = self._get(random_idx)
        return data

    def collate_fn(self, samples):
        return collate_h3_condition_samples(samples)
