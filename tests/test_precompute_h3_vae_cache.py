import torch

from fastwam.datasets.h3_vae_cache import (
    h3_vae_cache_path,
    initialize_h3_vae_cache,
    save_h3_vae_cache,
)
from scripts.precompute_h3_vae_cache import (
    _existing_cache_is_valid,
    _strict_dataset_getter,
)


def _write_valid_cache(cache_dir):
    initialize_h3_vae_cache(cache_dir, vae_fingerprint="sha256:vae")
    video = torch.zeros(3, 5, 32, 32)
    path = save_h3_vae_cache(
        cache_dir,
        video=video,
        clean_keyframe_latents=torch.zeros(24, 1, 2, 2),
        video_posterior_mean=torch.zeros(24, 2, 2, 2),
        video_posterior_logvar=torch.zeros(24, 2, 2, 2),
    )
    return video, path


def test_precompute_strict_skip_accepts_valid_payload(tmp_path):
    video, path = _write_valid_cache(tmp_path)

    assert _existing_cache_is_valid(tmp_path, video=video, path=path)


def test_precompute_strict_skip_rejects_corrupt_payload(tmp_path):
    video, path = _write_valid_cache(tmp_path)
    payload = torch.load(path, weights_only=True)
    payload["video_posterior_mean"][0, 0, 0, 0] = 1
    torch.save(payload, path)

    assert not _existing_cache_is_valid(tmp_path, video=video, path=path)


def test_precompute_strict_skip_rejects_truncated_payload(tmp_path):
    initialize_h3_vae_cache(tmp_path, vae_fingerprint="sha256:vae")
    video = torch.zeros(3, 5, 32, 32)
    path = h3_vae_cache_path(tmp_path, video)
    path.write_bytes(b"not-a-torch-payload")

    assert not _existing_cache_is_valid(tmp_path, video=video, path=path)


def test_precompute_requires_and_uses_strict_dataset_getter():
    class Dataset:
        def __getitem__(self, index):
            raise AssertionError("tolerant dataset access must not be used")

        def get_strict(self, index):
            return {"index": index}

    getter = _strict_dataset_getter(Dataset())

    assert getter(7) == {"index": 7}


def test_precompute_rejects_dataset_without_strict_getter():
    class TolerantOnlyDataset:
        def __getitem__(self, index):
            return {"index": index}

    try:
        _strict_dataset_getter(TolerantOnlyDataset())
    except TypeError as error:
        assert "get_strict" in str(error)
    else:
        raise AssertionError("VAE precompute must reject tolerant-only datasets")
