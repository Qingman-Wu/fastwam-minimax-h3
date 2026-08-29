import pytest

from fastwam.datasets.lerobot.robot_video_dataset import (
    build_video_sample_indices,
)


def test_32_actions_can_uniformly_select_22_rgb_frames_with_endpoints():
    indices = build_video_sample_indices(
        num_frames=33,
        action_video_freq_ratio=None,
        num_video_frames=22,
    )

    assert indices == [
        0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15,
        17, 18, 20, 21, 23, 24, 26, 27, 29, 30, 32,
    ]
    assert len(indices) == len(set(indices)) == 22


def test_explicit_video_frame_count_rejects_oversampling():
    with pytest.raises(ValueError, match="num_video_frames"):
        build_video_sample_indices(
            num_frames=5,
            action_video_freq_ratio=None,
            num_video_frames=6,
        )
