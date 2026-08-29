from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SegmentedAttentionLayout:
    h3_length: int
    action_length: int
    h3_valid: torch.Tensor
    action_valid: torch.Tensor

    def validate(self, batch_size: int, total_length: int) -> None:
        if self.h3_valid.shape != (batch_size, self.h3_length):
            raise ValueError("h3_valid does not match [B,P]")
        if self.action_valid.shape != (batch_size, self.action_length):
            raise ValueError("action_valid does not match [B,A]")
        if total_length != self.h3_length + 1 + self.action_length:
            raise ValueError("single-stream length must be P+1+A")


def _attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_valid: torch.Tensor,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=key_valid[:, None, None, :],
    ).transpose(1, 2)


def segmented_h3_state_action_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: SegmentedAttentionLayout,
) -> torch.Tensor:
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q/k/v must share [B,S,H,D]")
    batch_size, total_length = q.shape[:2]
    layout.validate(batch_size, total_length)

    h3_end = int(layout.h3_length)
    state_end = h3_end + 1
    action_end = state_end + int(layout.action_length)
    h3_valid = layout.h3_valid.to(device=q.device, dtype=torch.bool)
    action_valid = layout.action_valid.to(device=q.device, dtype=torch.bool)
    state_valid = torch.ones(
        (batch_size, 1), device=q.device, dtype=torch.bool
    )

    h3_output = _attend(
        q[:, :h3_end], k[:, :h3_end], v[:, :h3_end], h3_valid
    )
    state_key_valid = torch.cat((h3_valid, state_valid), dim=1)
    state_output = _attend(
        q[:, h3_end:state_end],
        k[:, :state_end],
        v[:, :state_end],
        state_key_valid,
    )
    all_key_valid = torch.cat((h3_valid, state_valid, action_valid), dim=1)
    action_output = _attend(
        q[:, state_end:action_end],
        k[:, :action_end],
        v[:, :action_end],
        all_key_valid,
    )

    h3_output = h3_output * h3_valid[:, :, None, None]
    action_output = action_output * action_valid[:, :, None, None]
    return torch.cat((h3_output, state_output, action_output), dim=1)
