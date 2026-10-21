"""Action-prior projection and VJP guidance for FastWAM's decreasing-sigma sampler."""

import torch


class ActionPriorInpainting:
    """Anchor to the same initial noise: x_sigma = (1-sigma)*prior + sigma*noise.

    Update weights are per horizon position: 0 fully constrains, 1 is free.
    Projection keeps zero-weight endpoints exact; VJP guidance is soft instead.
    """

    def __init__(self, prior, update_weights, noise):
        self.prior = torch.as_tensor(prior, device=noise.device, dtype=torch.float32)
        if self.prior.ndim == 2:
            self.prior = self.prior.unsqueeze(0)
        if self.prior.shape != noise.shape or not torch.isfinite(self.prior).all():
            raise ValueError(f"action_prior must be finite [H,D] or [1,H,D], expected {tuple(noise.shape)}")
        horizon = noise.shape[1]
        weights = torch.zeros(horizon, device=noise.device) if update_weights is None else torch.as_tensor(
            update_weights, device=noise.device, dtype=torch.float32
        )
        if weights.shape != (horizon,) or not ((weights >= 0) & (weights <= 1)).all():
            raise ValueError(f"action_update_weights must be finite [{horizon}] values in [0, 1]")
        self.weights = weights.reshape(1, horizon, 1)
        self.noise = noise.float().clone()

    def constrain(self, sample, sigma):
        # Tensor-only inside the sampling loop; no additional RNG or host sync.
        anchor = torch.lerp(self.prior, self.noise, sigma.float())
        mixed = torch.lerp(anchor, sample.float(), self.weights).to(sample.dtype)
        mixed = torch.where(self.weights == 0, anchor.to(sample.dtype), mixed)
        return torch.where(self.weights == 1, sample, mixed)

    def guided_velocity(self, sample, sigma, denoise, max_guidance_weight, *, vjp=None):
        """VJP through the clean estimate, not an identity-Jacobian correction.

        Based on Physical Intelligence's realtime_action algorithm:
        https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/main/src/model.py
        FastWAM uses sigma=1-t and v_sigma=-v_t, so guidance subtracts from velocity.
        """
        sigma = sigma.float()
        if vjp is not None:
            velocity, correction = vjp(sample, sigma, self.prior, self.weights)
        else:
            with torch.enable_grad():
                x = sample.detach().float().requires_grad_(True)
                velocity = denoise(x.to(sample.dtype))
                clean = x - sigma * velocity.float()
                residual = (self.prior - clean) * (1 - self.weights)
                correction = torch.autograd.grad(clean, x, grad_outputs=residual.detach())[0]
        strength = ((sigma.square() + (1 - sigma).square()) /
                    (sigma * (1 - sigma)).clamp_min(1e-8)).clamp(max=max_guidance_weight)
        return (velocity.detach().float() - strength * correction).to(sample.dtype).detach()
