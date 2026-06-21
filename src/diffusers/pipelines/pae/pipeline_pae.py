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

import torch

from ..._upstream import (
    DiffusionPipeline,
    ImagePipelineOutput,
    VaeImageProcessor,
    is_torch_xla_available,
    logging,
    randn_tensor,
    replace_example_docstring,
)

from ...models.autoencoders.autoencoder_pae import PAEAutoencoder
from ...models.transformers.transformer_lightning_dit import LightningDiT2DModel
from ...schedulers.scheduling_flow_match_pae import PAEFlowMatchScheduler


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)

EXAMPLE_DOC_STRING = r"""
    Examples:
        ```py
        >>> from pathlib import Path
        >>> import torch
        >>> from diffusers import DiffusionPipeline

        >>> # Local one-stop custom pipeline loading
        >>> model_dir = Path("/path/to/pae-dit-xl-diffusers/variant-name")
        >>> dtype = torch.bfloat16
        >>> pipe = DiffusionPipeline.from_pretrained(
        ...     str(model_dir),
        ...     local_files_only=True,
        ...     custom_pipeline=str(model_dir / "pipeline.py"),
        ...     trust_remote_code=True,
        ...     torch_dtype=dtype,
        ... )
        >>> pipe = pipe.to("cuda")

        >>> # pick words that exist in ImageNet
        >>> words = ["golden retriever", "umbrella"]
        >>> class_ids = pipe.get_label_ids(words)

        >>> generator = torch.manual_seed(33)
        >>> output = pipe(class_labels=class_ids, num_inference_steps=250, generator=generator)

        >>> image = output.images[0]

        >>> # Hugging Face Hub style model id: UserID/RepoID
        >>> # RepoID is usually like "pae-dit-xl-diffusers"
        >>> # Example: "your-user/pae-dit-xl-diffusers"
        ```
"""


class PAEPipeline(DiffusionPipeline):
    r"""
    Pipeline for class-conditional image generation with a PAE tokenizer and LightningDiT transformer.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Parameters:
        transformer ([`LightningDiT2DModel`]):
            A class-conditioned `LightningDiT2DModel` to denoise encoded image latents.
        vae ([`PAEAutoencoder`]):
            Prior-Aligned Autoencoder (PAE) model to decode latents back to pixel space.
        scheduler ([`PAEFlowMatchScheduler`]):
            A flow-matching scheduler used in combination with `transformer` to denoise latents.
    """

    model_cpu_offload_seq = "transformer->vae"
    _optional_components = ["vae"]

    def __init__(
        self,
        transformer: LightningDiT2DModel,
        scheduler: PAEFlowMatchScheduler,
        vae: PAEAutoencoder | None = None,
        id2label: dict[int, str] | None = None,
        latent_mean: torch.Tensor | None = None,
        latent_std: torch.Tensor | None = None,
        latent_multiplier: float = 1.0,
        downsample_ratio: int = 16,
    ):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae)
        self.register_to_config(
            latent_multiplier=latent_multiplier,
            downsample_ratio=downsample_ratio,
        )

        self.latent_mean = latent_mean
        self.latent_std = latent_std
        self.image_processor = VaeImageProcessor()

        self.labels: dict[str, int] = {}
        if id2label is not None:
            for key, value in id2label.items():
                for label in value.split(","):
                    self.labels[label.lstrip().rstrip()] = int(key)
            self.labels = dict(sorted(self.labels.items()))

    def get_label_ids(self, label: str | list[str]) -> list[int]:
        r"""
        Map ImageNet label strings to corresponding class ids.

        Parameters:
            label (`str` or `list` of `str`):
                Label strings to be mapped to class ids.

        Returns:
            `list` of `int`:
                Class ids to be processed by the pipeline.
        """
        if not isinstance(label, list):
            label = [label]

        for item in label:
            if item not in self.labels:
                raise ValueError(
                    f"{item} does not exist. Please make sure to select one of the following labels: \n {self.labels}."
                )

        return [self.labels[item] for item in label]

    def check_inputs(
        self,
        class_labels: list[int] | torch.LongTensor,
        height: int,
        width: int,
    ) -> None:
        r"""
        Validate pipeline inputs before generation.

        Parameters:
            class_labels (`list` of `int` or `torch.LongTensor`):
                ImageNet class ids for the images to be generated.
            height (`int`):
                Height in pixels of the generated image.
            width (`int`):
                Width in pixels of the generated image.
        """
        if height % self.config.downsample_ratio != 0 or width % self.config.downsample_ratio != 0:
            raise ValueError(
                f"`height` and `width` must be divisible by {self.config.downsample_ratio} but are {height} and {width}."
            )

        if isinstance(class_labels, torch.Tensor) and class_labels.ndim != 1:
            raise ValueError(f"`class_labels` must be a 1D tensor but got shape {class_labels.shape}.")

    def prepare_latents(
        self,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | list[torch.Generator] | None = None,
    ) -> torch.Tensor:
        r"""
        Prepare initial noisy latents for the denoising loop.

        Parameters:
            batch_size (`int`):
                Number of images to generate.
            num_channels (`int`):
                Number of latent channels.
            height (`int`):
                Pixel height of the output image.
            width (`int`):
                Pixel width of the output image.
            dtype (`torch.dtype`):
                Data type of the latent tensor.
            device (`torch.device`):
                Device on which to allocate latents.
            generator (`torch.Generator` or `list` of `torch.Generator`, *optional*):
                Random generator for reproducible sampling.

        Returns:
            `torch.Tensor`:
                Initial latent tensor with shape `(batch_size, num_channels, latent_h, latent_w)`.
        """
        latent_height = height // self.config.downsample_ratio
        latent_width = width // self.config.downsample_ratio
        shape = (batch_size, num_channels, latent_height, latent_width)

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        return randn_tensor(shape, generator=generator, device=device, dtype=dtype)

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        r"""
        Denormalize and decode latents to pixel space.

        Parameters:
            latents (`torch.Tensor`):
                Denoised latent tensor.

        Returns:
            `torch.Tensor`:
                Decoded image tensor in `[0, 1]`.
        """
        if self.vae is None:
            raise ValueError("PAEPipeline requires a PAE autoencoder (`vae`) for decoding.")

        if self.latent_mean is not None and self.latent_std is not None:
            mean = self.latent_mean.to(device=latents.device, dtype=latents.dtype)
            std = self.latent_std.to(device=latents.device, dtype=latents.dtype)
            latents = (latents * std) / self.config.latent_multiplier + mean

        image = self.vae.decode(latents)
        return torch.clamp(image, 0.0, 1.0)

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        class_labels: list[int] | torch.LongTensor,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 250,
        guidance_scale: float = 1.0,
        guidance_interval: tuple[float, float] = (0.0, 1.0),
        cfg_interval_start: float = 0.0,
        mode: str = "ode",
        heun: bool = False,
        generator: torch.Generator | list[torch.Generator] | None = None,
        output_type: str | None = "pil",
        return_dict: bool = True,
    ) -> ImagePipelineOutput | tuple:
        r"""
        The call function to the pipeline for generation.

        Args:
            class_labels (`list` of `int` or `torch.LongTensor`):
                ImageNet class labels for the images to be generated.
            height (`int`, *optional*, defaults to `transformer.config.input_size * downsample_ratio`):
                The height in pixels of the generated image.
            width (`int`, *optional*, defaults to `transformer.config.input_size * downsample_ratio`):
                The width in pixels of the generated image.
            num_inference_steps (`int`, *optional*, defaults to 250):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            guidance_scale (`float`, *optional*, defaults to 1.0):
                A higher guidance scale value encourages the model to generate images closely linked to the class
                label at the expense of lower image quality. Guidance scale is enabled when `guidance_scale > 1`.
            guidance_interval (`tuple` of `float`, *optional*, defaults to `(0.0, 1.0)`):
                Timestep interval in which classifier-free guidance is active.
            cfg_interval_start (`float`, *optional*, defaults to 0.0):
                Timestep below which CFG is disabled when `guidance_scale > 1`.
            mode (`str`, *optional*, defaults to `"ode"`):
                Sampling mode passed to the flow-matching scheduler (`"ode"` or `"sde"`).
            heun (`bool`, *optional*, defaults to `False`):
                Whether to use Heun correction for ODE sampling.
            generator (`torch.Generator` or `list` of `torch.Generator`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return an [`~pipelines.ImagePipelineOutput`] instead of a plain tuple.

        Examples:

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.ImagePipelineOutput`] is returned, otherwise a `tuple` is
                returned where the first element is a list with the generated images.
        """
        # 0. Default height and width to transformer native resolution
        native_size = self.transformer.config.input_size * self.config.downsample_ratio
        if height is None:
            height = native_size
        if width is None:
            width = native_size

        # 1. Check inputs
        self.check_inputs(class_labels, height, width)

        # 2. Define call parameters
        if isinstance(class_labels, int):
            class_labels = [class_labels]
        if not torch.is_tensor(class_labels):
            class_labels = torch.tensor(class_labels, dtype=torch.long)
        batch_size = class_labels.shape[0]
        device = self._execution_device
        model_dtype = self.transformer.dtype
        class_labels = class_labels.to(device=device, dtype=torch.long)
        null_label = self.transformer.config.num_classes

        # 3. Encode input condition (class labels are used directly)
        do_classifier_free_guidance = guidance_scale > 1.0

        # 4. Prepare timesteps
        timesteps = self.scheduler.set_timesteps(num_inference_steps, device=device, mode=mode)

        # 5. Prepare latent variables
        latents = self.prepare_latents(
            batch_size,
            self.transformer.config.in_channels,
            height,
            width,
            model_dtype,
            device,
            generator,
        )

        # 6. Prepare extra step kwargs (flow-matching scheduler uses generator in SDE mode)
        extra_step_kwargs = {"generator": generator} if generator is not None else {}

        # 7. Denoising loop
        for index, timestep in enumerate(timesteps[:-1]):
            next_timestep = timesteps[index + 1]
            t_value = float(timestep)
            guidance_active = do_classifier_free_guidance and guidance_interval[0] <= t_value <= guidance_interval[1]
            timestep_tensor = torch.full((batch_size,), t_value, device=device, dtype=model_dtype)

            if guidance_active:
                doubled = torch.cat([latents, latents], dim=0)
                labels = torch.cat(
                    [class_labels, torch.full((batch_size,), null_label, device=device, dtype=torch.long)],
                    dim=0,
                )
                model_output = self.transformer.forward_with_cfg(
                    doubled.to(dtype=model_dtype),
                    timestep_tensor.repeat(2),
                    labels,
                    guidance_scale,
                    cfg_interval=True,
                    cfg_interval_start=cfg_interval_start,
                )
            else:
                model_output = self.transformer(
                    latents.to(dtype=model_dtype),
                    timestep_tensor,
                    class_labels,
                    return_dict=True,
                ).sample

            if heun and mode == "ode" and index < len(timesteps) - 2:
                provisional = self.scheduler.step(
                    model_output,
                    timestep[None],
                    latents,
                    next_timestep[None],
                ).prev_sample
                next_t = torch.full((batch_size,), float(next_timestep), device=device, dtype=model_dtype)
                if guidance_active:
                    doubled = torch.cat([provisional, provisional], dim=0)
                    labels = torch.cat(
                        [class_labels, torch.full((batch_size,), null_label, device=device, dtype=torch.long)],
                        dim=0,
                    )
                    next_output = self.transformer.forward_with_cfg(
                        doubled.to(dtype=model_dtype),
                        next_t.repeat(2),
                        labels,
                        guidance_scale,
                        cfg_interval=True,
                        cfg_interval_start=cfg_interval_start,
                    )
                else:
                    next_output = self.transformer(
                        provisional.to(dtype=model_dtype),
                        next_t,
                        class_labels,
                        return_dict=True,
                    ).sample
                latents = self.scheduler.step_heun(
                    model_output, next_output, timestep[None], latents, next_timestep[None]
                ).prev_sample
            else:
                latents = self.scheduler.step(
                    model_output,
                    timestep[None],
                    latents,
                    next_timestep[None],
                    **extra_step_kwargs,
                ).prev_sample

            if XLA_AVAILABLE:
                xm.mark_step()

        image = self.decode_latents(latents.to(dtype=model_dtype))
        image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return ImagePipelineOutput(images=image)
