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

import inspect
from types import SimpleNamespace
from typing import Any

import torch

try:
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline, ImagePipelineOutput
    from diffusers.utils import is_torch_xla_available, replace_example_docstring
    from diffusers.utils.torch_utils import randn_tensor
except Exception:  # pragma: no cover
    class ImagePipelineOutput(dict):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.__dict__.update(kwargs)

    class _ProgressBar:
        def __init__(self, total=None):
            self.total = total

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def update(self, n=1):
            pass

    class DiffusionPipeline:
        def register_modules(self, **kwargs):
            for name, module in kwargs.items():
                setattr(self, name, module)

        @property
        def _execution_device(self):
            return torch.device("cpu")

        def maybe_free_model_hooks(self):
            pass

        def progress_bar(self, iterable=None, total=None):
            return iterable if iterable is not None else _ProgressBar(total)

        def register_to_config(self, **kwargs):
            config = getattr(self, "config", SimpleNamespace())
            for name, value in kwargs.items():
                setattr(config, name, value)
            self.config = config

    class VaeImageProcessor:
        def postprocess(self, image, output_type="pil"):
            return image

    def is_torch_xla_available():
        return False

    def randn_tensor(shape, generator=None, device=None, dtype=None):
        return torch.randn(shape, generator=generator, device=device, dtype=dtype)

    def replace_example_docstring(_docstring):
        def decorator(fn):
            return fn

        return decorator


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


PAEPipelineOutput = ImagePipelineOutput


EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> from pathlib import Path
        >>> import torch
        >>> from diffusers import DiffusionPipeline

        >>> # Local one-stop custom pipeline loading.
        >>> model_dir = Path("/path/to/modelname-diffusers/pae-dit-xl")
        >>> dtype = torch.bfloat16
        >>> pipe = DiffusionPipeline.from_pretrained(
        ...     str(model_dir),
        ...     local_files_only=True,
        ...     custom_pipeline=str(model_dir / "pipeline.py"),
        ...     trust_remote_code=True,
        ...     torch_dtype=dtype,
        ... )
        >>> pipe = pipe.to("cuda")

        >>> generator = torch.Generator(device="cuda").manual_seed(33)
        >>> image = pipe(class_labels=[207], num_inference_steps=250, generator=generator).images[0]

        >>> # Hugging Face Hub style model id: UserID/RepoID
        >>> # Example: "your-user/pae-dit-xl-diffusers"
        ```
"""


def _get_config_value(component: Any, name: str, default: Any = None) -> Any:
    r"""
    Read `name` from a component or its Diffusers config.

    Args:
        component (`Any`):
            A model, scheduler, or similar object that may expose an attribute or a `.config` object.
        name (`str`):
            The attribute/config key to read.
        default (`Any`, *optional*):
            Value returned when neither the component nor its config defines `name`.

    Returns:
        `Any`:
            The requested value when present, otherwise `default`.
    """

    if hasattr(component, name):
        return getattr(component, name)
    config = getattr(component, "config", None)
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


class PAEPipeline(DiffusionPipeline):
    r"""
    Class-conditional image generation with a PAE tokenizer and LightningDiT transformer.

    This pipeline follows the class-conditional DiT pipeline structure while preserving the PAE flow-matching scheduler
    contract. Components are stored in separate subfolders (`transformer/`, `scheduler/`, `vae/`) and loaded via
    `DiffusionPipeline.from_pretrained`.

    Args:
        transformer (`LightningDiT2DModel`):
            A class-conditional LightningDiT transformer that predicts flow velocities in PAE latent space.
        scheduler (`PAEFlowMatchScheduler`):
            A flow-matching scheduler used with `transformer` to integrate latent samples from noise to data.
        vae (`PAEAutoencoder`, *optional*):
            A PAE autoencoder used to decode generated latents into images. Required unless `output_type="latent"`.
        latent_mean (`torch.Tensor`, *optional*):
            Optional latent mean used to denormalize generated latents before decoding.
        latent_std (`torch.Tensor`, *optional*):
            Optional latent standard deviation used to denormalize generated latents before decoding.
        latent_multiplier (`float`, *optional*, defaults to `1.0`):
            Scale factor paired with `latent_mean` and `latent_std` during latent denormalization.
        downsample_ratio (`int`, *optional*, defaults to `16`):
            Ratio between image resolution and transformer latent grid resolution.
        id2label (`dict[int, str]`, *optional*):
            Optional ImageNet class id to label mapping used by [`get_label_ids`].
    """

    model_cpu_offload_seq = "transformer->vae"
    _optional_components = ["vae"]

    def __init__(
        self,
        transformer: Any,
        scheduler: Any,
        vae: Any | None = None,
        latent_mean: torch.Tensor | None = None,
        latent_std: torch.Tensor | None = None,
        latent_multiplier: float = 1.0,
        downsample_ratio: int = 16,
        id2label: dict[int, str] | None = None,
    ) -> None:
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, vae=vae)
        self.image_processor = VaeImageProcessor()
        self.latent_mean = latent_mean
        self.latent_std = latent_std
        self.register_to_config(
            latent_multiplier=latent_multiplier,
            downsample_ratio=downsample_ratio,
            id2label=id2label,
        )
        self.labels = {}
        if id2label is not None:
            for key, value in id2label.items():
                for label in value.split(","):
                    self.labels[label.strip()] = int(key)
            self.labels = dict(sorted(self.labels.items()))

    def get_label_ids(self, label: str | list[str]) -> list[int]:
        r"""
        Map ImageNet label strings to class ids.

        Args:
            label (`str` or `list[str]`):
                One label string or a list of label strings to look up in `self.labels`.

        Returns:
            `list[int]`:
                Class ids corresponding to `label`.
        """

        labels = [label] if isinstance(label, str) else label
        for value in labels:
            if value not in self.labels:
                raise ValueError(
                    f"{value} does not exist. Please make sure to select one of the following labels:\n"
                    f"{self.labels}."
                )
        return [self.labels[value] for value in labels]

    def check_inputs(
        self,
        class_labels: int | list[int] | torch.LongTensor,
        height: int,
        width: int,
        num_inference_steps: int,
        guidance_scale: float,
        guidance_interval: tuple[float, float],
        output_type: str,
    ) -> None:
        r"""
        Validate class-conditional generation inputs.

        Args:
            class_labels (`int`, `list[int]`, or `torch.LongTensor`):
                ImageNet class ids for the images to generate.
            height (`int`):
                Generated image height in pixels. Must be divisible by `downsample_ratio`.
            width (`int`):
                Generated image width in pixels. Must be divisible by `downsample_ratio`.
            num_inference_steps (`int`):
                Number of denoising/integration steps to run. Must be positive.
            guidance_scale (`float`):
                Classifier-free guidance scale. Guidance is enabled when this value is greater than `1`.
            guidance_interval (`tuple[float, float]`):
                Inclusive normalized timestep interval where classifier-free guidance can be applied.
            output_type (`str`):
                Requested output format. Supported values are `"pil"`, `"np"`, `"pt"`, and `"latent"`.
        """

        if not isinstance(class_labels, (int, list, torch.Tensor)):
            raise TypeError(
                "`class_labels` must be an int, a list of ints, or a torch.LongTensor, but received "
                f"{type(class_labels)}."
            )
        if height % self.config.downsample_ratio != 0 or width % self.config.downsample_ratio != 0:
            raise ValueError(
                "`height` and `width` must be divisible by `downsample_ratio` "
                f"({self.config.downsample_ratio}), but received {height} and {width}."
            )
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be a positive integer, but received {num_inference_steps}.")
        if guidance_scale < 1.0:
            raise ValueError(f"`guidance_scale` must be greater than or equal to 1.0, but received {guidance_scale}.")
        if (
            not isinstance(guidance_interval, (tuple, list))
            or len(guidance_interval) != 2
            or guidance_interval[0] > guidance_interval[1]
        ):
            raise ValueError(
                "`guidance_interval` must be a tuple of two increasing values, but received "
                f"{guidance_interval}."
            )
        if output_type not in {"pil", "np", "pt", "latent"}:
            raise ValueError("`output_type` must be one of 'pil', 'np', 'pt', or 'latent'.")

    def prepare_class_labels(
        self,
        class_labels: int | list[int] | torch.LongTensor,
        device: torch.device,
    ) -> torch.LongTensor:
        r"""
        Convert class labels to a one-dimensional tensor on the execution device.

        Args:
            class_labels (`int`, `list[int]`, or `torch.LongTensor`):
                ImageNet class ids for the generated batch.
            device (`torch.device`):
                Device on which the transformer will run.

        Returns:
            `torch.LongTensor`:
                A one-dimensional tensor of class ids on `device`.
        """

        if isinstance(class_labels, int):
            class_labels = [class_labels]
        if not torch.is_tensor(class_labels):
            class_labels = torch.tensor(class_labels, device=device, dtype=torch.long)
        else:
            class_labels = class_labels.to(device=device, dtype=torch.long)
        return class_labels.reshape(-1)

    def prepare_timesteps(
        self,
        num_inference_steps: int,
        device: torch.device,
        mode: str,
    ) -> torch.Tensor:
        r"""
        Prepare scheduler timesteps for PAE flow matching.

        Args:
            num_inference_steps (`int`):
                Number of integration steps to request from the scheduler.
            device (`torch.device`):
                Device for scheduler timesteps.
            mode (`str`):
                Scheduler mode. PAE supports `"ode"` and `"sde"`.

        Returns:
            `torch.Tensor`:
                A timestep tensor that includes the terminal next timestep.
        """

        return self.scheduler.set_timesteps(num_inference_steps, device=device, mode=mode)

    def prepare_latents(
        self,
        batch_size: int,
        num_channels: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""
        Prepare initial Gaussian latents for generation.

        Args:
            batch_size (`int`):
                Number of latent samples to prepare.
            num_channels (`int`):
                Number of latent channels expected by the transformer.
            height (`int`):
                Target image height in pixels.
            width (`int`):
                Target image width in pixels.
            dtype (`torch.dtype`):
                Data type for generated latents.
            device (`torch.device`):
                Device for generated latents.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator used for reproducible sampling.
            latents (`torch.Tensor`, *optional*):
                Pre-generated latents. If provided, these are moved to `device` instead of sampled.

        Returns:
            `torch.Tensor`:
                Initial latent tensor of shape `(batch_size, num_channels, height/downsample_ratio,
                width/downsample_ratio)`.
        """

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested a batch size of "
                f"{batch_size}."
            )
        latent_height = height // self.config.downsample_ratio
        latent_width = width // self.config.downsample_ratio
        shape = (batch_size, num_channels, latent_height, latent_width)
        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            if latents.shape != shape:
                raise ValueError(f"Unexpected `latents` shape, got {latents.shape}, expected {shape}.")
            latents = latents.to(device=device, dtype=dtype)
        return latents

    def prepare_extra_step_kwargs(
        self,
        generator: torch.Generator | list[torch.Generator] | None,
    ) -> dict[str, Any]:
        r"""
        Prepare scheduler step kwargs accepted by the active scheduler.

        Args:
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator forwarded to schedulers that accept a `generator` argument.

        Returns:
            `dict[str, Any]`:
                Extra keyword arguments for `scheduler.step`.
        """

        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        return {"generator": generator} if accepts_generator else {}

    def _denormalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        r"""
        Denormalize generated PAE latents before decoding.

        Args:
            latents (`torch.Tensor`):
                Generated latent tensor.

        Returns:
            `torch.Tensor`:
                Denormalized latent tensor.
        """

        if self.latent_mean is None or self.latent_std is None:
            return latents
        mean = self.latent_mean.to(device=latents.device, dtype=latents.dtype)
        std = self.latent_std.to(device=latents.device, dtype=latents.dtype)
        return (latents * std) / self.config.latent_multiplier + mean

    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        r"""
        Decode generated latents into image tensors.

        Args:
            latents (`torch.Tensor`):
                Generated PAE latent tensor.

        Returns:
            `torch.Tensor`:
                Decoded image tensor in pixel space.
        """

        if self.vae is None:
            raise ValueError('PAEPipeline requires a PAE autoencoder (`vae`) unless `output_type="latent"`.')
        latents = self._denormalize_latents(latents)
        return self.vae.decode(latents)

    def _guidance_is_active(
        self,
        timestep: torch.Tensor,
        guidance_scale: float,
        guidance_interval: tuple[float, float],
        cfg_interval_start: float,
    ) -> bool:
        r"""
        Decide whether classifier-free guidance should run at a timestep.

        Args:
            timestep (`torch.Tensor`):
                Current scalar scheduler timestep.
            guidance_scale (`float`):
                Classifier-free guidance scale.
            guidance_interval (`tuple[float, float]`):
                Inclusive interval where guidance is allowed.
            cfg_interval_start (`float`):
                Lower timestep bound for applying the guidance delta.

        Returns:
            `bool`:
                Whether classifier-free guidance should be applied.
        """

        timestep_value = float(timestep)
        return guidance_scale > 1.0 and guidance_interval[0] <= timestep_value <= guidance_interval[1] and (
            timestep_value >= cfg_interval_start
        )

    def _predict_model_output(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        class_labels: torch.LongTensor,
        null_label: int,
        guidance_scale: float,
        guidance_active: bool,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        r"""
        Predict the PAE flow velocity for one scheduler timestep.

        Args:
            latents (`torch.Tensor`):
                Current latent tensor.
            timestep (`torch.Tensor`):
                Scalar scheduler timestep.
            class_labels (`torch.LongTensor`):
                Conditional class labels for the batch.
            null_label (`int`):
                Unconditional class id used for classifier-free guidance.
            guidance_scale (`float`):
                Classifier-free guidance scale.
            guidance_active (`bool`):
                Whether to run conditional and unconditional branches.
            dtype (`torch.dtype`):
                Transformer computation dtype.

        Returns:
            `torch.Tensor`:
                Predicted model output for `latents`.
        """

        batch_size = class_labels.shape[0]
        timestep_tensor = torch.full((batch_size,), float(timestep), device=latents.device, dtype=dtype)
        if not guidance_active:
            return self.transformer(
                latents.to(dtype=dtype),
                timestep=timestep_tensor,
                class_labels=class_labels,
                return_dict=True,
            ).sample

        latent_model_input = torch.cat([latents, latents], dim=0)
        class_labels_input = torch.cat(
            [class_labels, torch.full((batch_size,), null_label, device=latents.device, dtype=torch.long)],
            dim=0,
        )
        timestep_tensor = timestep_tensor.repeat(2)
        noise_pred = self.transformer(
            latent_model_input.to(dtype=dtype),
            timestep=timestep_tensor,
            class_labels=class_labels_input,
            return_dict=True,
        ).sample
        noise_pred_text, noise_pred_uncond = noise_pred.chunk(2)
        return noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        class_labels: int | list[int] | torch.LongTensor,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 250,
        guidance_scale: float = 1.0,
        guidance_interval: tuple[float, float] = (0.0, 1.0),
        cfg_interval_start: float = 0.0,
        mode: str = "ode",
        heun: bool = False,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> ImagePipelineOutput | tuple:
        r"""
        Generate class-conditional images or latents.

        Args:
            class_labels (`int`, `list[int]`, or `torch.LongTensor`):
                ImageNet class ids for the images to generate.
            height (`int`, *optional*):
                Generated image height in pixels. Defaults to the transformer native latent resolution multiplied by
                `downsample_ratio`.
            width (`int`, *optional*):
                Generated image width in pixels. Defaults to the transformer native latent resolution multiplied by
                `downsample_ratio`.
            num_inference_steps (`int`, *optional*, defaults to `250`):
                Number of scheduler integration steps.
            guidance_scale (`float`, *optional*, defaults to `1.0`):
                Classifier-free guidance scale. Guidance is enabled when `guidance_scale > 1`.
            guidance_interval (`tuple[float, float]`, *optional*, defaults to `(0.0, 1.0)`):
                Inclusive normalized timestep interval where classifier-free guidance can be applied.
            cfg_interval_start (`float`, *optional*, defaults to `0.0`):
                Lower timestep bound used to disable the guidance delta for late timesteps.
            mode (`str`, *optional*, defaults to `"ode"`):
                Scheduler integration mode. PAE supports `"ode"` and `"sde"`.
            heun (`bool`, *optional*, defaults to `False`):
                Whether to use a Heun correction. Only valid with ODE sampling.
            generator (`torch.Generator` or `list[torch.Generator]`, *optional*):
                Random generator used for reproducible latent sampling.
            latents (`torch.Tensor`, *optional*):
                Pre-generated initial latents. If provided, sampling starts from these latents.
            output_type (`str`, *optional*, defaults to `"pil"`):
                Output format. Choose between `"pil"`, `"np"`, `"pt"`, or `"latent"`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether to return an [`ImagePipelineOutput`] instead of a tuple.

        Examples:

        Returns:
            [`~pipelines.ImagePipelineOutput`] or `tuple`:
                If `return_dict` is `True`, an [`ImagePipelineOutput`] is returned. Otherwise a tuple is returned with
                the generated images or latents as the first element.
        """

        # 0. Default height and width to transformer native latent resolution.
        latent_size = _get_config_value(self.transformer, "input_size")
        if latent_size is None:
            latent_size = _get_config_value(self.transformer, "sample_size")
        if latent_size is None:
            raise ValueError("Could not infer transformer native latent resolution from `input_size` or `sample_size`.")
        if isinstance(latent_size, (tuple, list)):
            latent_height, latent_width = latent_size
        else:
            latent_height = latent_width = latent_size
        height = height or int(latent_height) * self.config.downsample_ratio
        width = width or int(latent_width) * self.config.downsample_ratio

        # 1. Check inputs.
        self.check_inputs(
            class_labels,
            height,
            width,
            num_inference_steps,
            guidance_scale,
            guidance_interval,
            output_type,
        )

        # 2. Define call parameters.
        device = self._execution_device
        model_dtype = getattr(self.transformer, "dtype", None)
        if model_dtype is None:
            model_dtype = next(self.transformer.parameters()).dtype
        class_labels = self.prepare_class_labels(class_labels, device)
        batch_size = class_labels.shape[0]

        num_channels = _get_config_value(self.transformer, "in_channels")
        if num_channels is None:
            raise ValueError("Could not infer transformer input channels from `in_channels`.")
        num_classes = _get_config_value(self.transformer, "num_classes")
        if num_classes is None:
            num_classes = getattr(getattr(self.transformer, "y_embedder", None), "num_classes", None)
        if num_classes is None:
            raise ValueError("Could not infer transformer number of classes from `num_classes`.")

        # 3. Encode input condition.
        null_label = int(num_classes)

        # 4. Prepare timesteps.
        timestep_device = "cpu" if XLA_AVAILABLE else device
        timesteps = self.prepare_timesteps(num_inference_steps, timestep_device, mode)

        # 5. Prepare latent variables.
        latents = self.prepare_latents(
            batch_size,
            int(num_channels),
            height,
            width,
            model_dtype,
            device,
            generator,
            latents,
        )

        # 6. Prepare extra step kwargs.
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator)

        # 7. Denoising loop.
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for index, timestep in enumerate(timesteps[:-1]):
                next_timestep = timesteps[index + 1]
                guidance_active = self._guidance_is_active(
                    timestep, guidance_scale, guidance_interval, cfg_interval_start
                )
                model_output = self._predict_model_output(
                    latents,
                    timestep,
                    class_labels,
                    null_label,
                    guidance_scale,
                    guidance_active,
                    model_dtype,
                )

                if heun and mode == "ode" and index < len(timesteps) - 2:
                    provisional = self.scheduler.step(
                        model_output,
                        timestep[None],
                        latents,
                        next_timestep[None],
                        return_dict=True,
                        **extra_step_kwargs,
                    ).prev_sample
                    next_guidance_active = self._guidance_is_active(
                        next_timestep, guidance_scale, guidance_interval, cfg_interval_start
                    )
                    next_output = self._predict_model_output(
                        provisional,
                        next_timestep,
                        class_labels,
                        null_label,
                        guidance_scale,
                        next_guidance_active,
                        model_dtype,
                    )
                    latents = self.scheduler.step_heun(
                        model_output,
                        next_output,
                        timestep[None],
                        latents,
                        next_timestep[None],
                        return_dict=True,
                    ).prev_sample
                else:
                    latents = self.scheduler.step(
                        model_output,
                        timestep[None],
                        latents,
                        next_timestep[None],
                        return_dict=True,
                        **extra_step_kwargs,
                    ).prev_sample

                progress_bar.update()
                if XLA_AVAILABLE:
                    xm.mark_step()

        if output_type == "latent":
            image = latents
        else:
            image = self._decode_latents(latents.to(dtype=model_dtype))
            image = torch.clamp(image, 0.0, 1.0)
            image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models.
        self.maybe_free_model_hooks()
        if not return_dict:
            return (image,)
        return ImagePipelineOutput(images=image)
