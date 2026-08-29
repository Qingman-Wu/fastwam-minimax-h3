import torch

from fastwam.datasets.h3_vae_cache import (
    h3_vae_cache_path,
    initialize_h3_vae_cache,
    load_h3_vae_cache,
    save_h3_vae_cache,
)
from scripts.precompute_h3_vae_cache import (
    _StrictVideoSubset,
    _build_strict_video_loader,
    _encode_and_save_clips,
    _existing_cache_is_valid,
    _strict_dataset_getter,
)


class _SpawnableStrictDataset:
    def __getitem__(self, index):
        raise AssertionError("tolerant dataset access must not be used")

    def get_strict(self, index):
        return {"video": torch.full((3, 5, 2, 2), float(index))}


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


def test_strict_video_subset_maps_rank_indices_without_tolerant_access():
    class Dataset:
        def __getitem__(self, index):
            raise AssertionError("tolerant dataset access must not be used")

        def get_strict(self, index):
            return {"video": torch.full((3, 5, 2, 2), float(index))}

    subset = _StrictVideoSubset(Dataset(), [7, 11])

    assert len(subset) == 2
    assert torch.equal(subset[0], torch.full((3, 5, 2, 2), 7.0))
    assert torch.equal(subset[1], torch.full((3, 5, 2, 2), 11.0))


def test_strict_video_loader_uses_spawn_after_cuda_initialization():
    loader = _build_strict_video_loader(
        _SpawnableStrictDataset(),
        [7, 11],
        batch_size=2,
        num_workers=1,
    )

    assert loader.multiprocessing_context.get_start_method() == "spawn"


def test_precompute_encodes_prefetched_clips_independently(tmp_path):
    class FakeVAE:
        def __init__(self):
            self.keyframe_batch_sizes = []
            self.video_batch_sizes = []

        def encode_keyframe_condition(self, image, seed):
            assert seed == 42
            self.keyframe_batch_sizes.append(image.shape[0])
            return torch.zeros(image.shape[0], 24, 1, 2, 2)

        def encode_video_posterior(self, video):
            self.video_batch_sizes.append(video.shape[0])
            shape = (video.shape[0], 24, 2, 2, 2)
            return torch.zeros(shape), torch.zeros(shape)

    initialize_h3_vae_cache(tmp_path, vae_fingerprint="sha256:vae")
    videos = [
        torch.full((3, 5, 32, 32), float(index)) for index in range(2)
    ]
    vae = FakeVAE()

    paths = _encode_and_save_clips(
        tmp_path,
        vae=vae,
        videos=videos,
        device=torch.device("cpu"),
    )

    assert vae.keyframe_batch_sizes == [1, 1]
    assert vae.video_batch_sizes == [1, 1]
    assert len(paths) == 2
    assert len(set(paths)) == 2
    for video in videos:
        loaded = load_h3_vae_cache(tmp_path, video=video)
        assert loaded["video_posterior_mean"].shape == (24, 2, 2, 2)
