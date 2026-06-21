# Copyright 2026 The HuggingFace Team and PAE authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from diffusers.models.transformers import LightningDiT2DModel
from diffusers.pipelines.pae import PAEPipeline
from diffusers.schedulers import PAEFlowMatchScheduler


def test_lightning_dit_forward():
    model = LightningDiT2DModel(
        input_size=16,
        patch_size=1,
        in_channels=32,
        hidden_size=64,
        depth=2,
        num_heads=4,
        num_classes=10,
        use_swiglu=True,
        use_rope=True,
        use_rmsnorm=True,
    )
    latents = torch.randn(2, 32, 16, 16)
    out = model(latents, timestep=torch.tensor([1.0, 0.5]), class_labels=torch.tensor([1, 2]))
    assert out.sample.shape == latents.shape


def test_scheduler_ode_step():
    scheduler = PAEFlowMatchScheduler(mode="ode")
    sample = torch.ones(1, 32, 16, 16)
    velocity = torch.full_like(sample, 2.0)
    output = scheduler.step(velocity, torch.tensor([1.0]), sample, torch.tensor([0.75]))
    assert torch.allclose(output.prev_sample, torch.full_like(sample, 0.5))


def test_pae_pipeline_latent_output_with_guidance():
    class DummyTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(input_size=2, in_channels=4, num_classes=10)

        def forward(self, hidden_states, timestep=None, class_labels=None, return_dict=True):
            sample = torch.ones_like(hidden_states) * class_labels.float().view(-1, 1, 1, 1)
            if not return_dict:
                return (sample,)
            return SimpleNamespace(sample=sample)

    class DummyScheduler:
        def set_timesteps(self, num_inference_steps, device=None, mode="ode"):
            return torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)

        def step(self, model_output, timestep, sample, next_timestep, generator=None, return_dict=True):
            prev_sample = sample + (next_timestep[0] - timestep[0]) * model_output
            if not return_dict:
                return (prev_sample,)
            return SimpleNamespace(prev_sample=prev_sample)

    pipe = PAEPipeline(transformer=DummyTransformer(), scheduler=DummyScheduler())
    latents = torch.zeros(1, 4, 2, 2)
    output = pipe(
        class_labels=3,
        num_inference_steps=1,
        guidance_scale=2.0,
        latents=latents,
        output_type="latent",
    )

    assert output.images.shape == (1, 4, 2, 2)
    assert torch.allclose(output.images, torch.full((1, 4, 2, 2), 4.0))
