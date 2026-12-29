"""Free-motion residual model and batched reference hybrid controller.

All poses/velocities/commands are normalized by the caller. Geometry must bound
the entire proposed motion, including the other arm and static scene. For
multiple colliders, supply the least separated pair per world.
"""

import torch
from torch import nn


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(48, 64), nn.ReLU(), nn.Linear(64, 32))

    def forward(self, state, command):
        return state + self.layers(
            torch.cat([state, command], -1).to(self.layers[0].weight.dtype)
        ).to(state.dtype)

    @torch.no_grad()
    def export(self, fp16=True):
        """Contiguous device storage for Hybrid.weights. Retain while in use."""
        return torch.cat([p.flatten() for p in self.parameters()]).to(
            torch.float16 if fp16 else torch.float32
        )


def fit(state, command, next_state, steps=100):
    """Fit only on verified contact-free transitions from the analytical solver."""
    model = Dynamics().to(state)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(steps):
        loss = nn.functional.mse_loss(model(state, command), next_state)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def exit_test(delta, extent, disturbed):
    valid = (
        torch.isfinite(delta).all(-1)
        & torch.isfinite(extent).all(-1)
        & (extent >= 0).all(-1)
    )
    return ~valid | disturbed.bool() | (delta.abs() <= extent).all(-1)


class Switcher:
    def __init__(self, n, scale, window=8):
        if (
            window < 1
            or n < 1
            or scale.shape != (32,)
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError("positive window, worlds and 32 finite scales required")
        self.window = window
        self.scale = scale.float().clone()
        self.neural = torch.zeros(n, dtype=torch.bool, device=scale.device)
        self.frames = torch.zeros_like(self.neural, dtype=torch.long)
        self.shadow = scale.new_zeros((n, 32), dtype=torch.float32)
        self.sums = scale.new_zeros((n, 4), dtype=torch.float32)

    def reset(self, mask):
        self.neural.masked_fill_(mask, False)
        self.frames.masked_fill_(mask, 0)
        self.sums.masked_fill_(mask[:, None], 0)

    @torch.no_grad()
    def step(self, model, state, command, delta, extent, disturbed, solver):
        """solver(mask,state,command) returns (next_state, exhausted[N]).

        The returned mask describes THIS step. Successful agreement permits
        neural execution on the following step only.
        """
        blocked = exit_test(delta, extent, disturbed)
        self.reset(blocked)
        x = torch.where((self.frames > 0)[:, None], self.shadow, state)
        pred = model(x, command).float()
        blocked |= ~torch.isfinite(pred).all(-1) | ~torch.isfinite(state).all(-1)
        analytical = ~self.neural | blocked
        actual, exhausted = solver(analytical, state, command)
        result = torch.where(analytical[:, None], actual, pred)
        self.shadow.copy_(pred)
        self.frames += analytical.long()
        # The masked solver may leave skipped rows undefined, including NaNs.
        err_sq = ((pred - actual) / self.scale).square().reshape(-1, 4, 8).sum(-1)
        self.sums += torch.where(analytical[:, None], err_sq, 0.0)
        bad = (self.sums > 2 * self.frames[:, None]).any(-1) | ~torch.isfinite(
            self.sums
        ).all(-1)
        self.reset(blocked | (analytical & (exhausted.bool() | bad)))
        ready = self.frames >= self.window
        self.reset(ready)
        self.neural |= ready
        return result, analytical
