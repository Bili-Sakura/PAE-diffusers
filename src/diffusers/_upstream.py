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

"""Import symbols from the installed Hugging Face diffusers distribution.

This local package is also named ``diffusers`` for upstreaming compatibility, so
direct ``from diffusers...`` imports would resolve to this tree instead of the
installed library. Centralize those imports here.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def _load_upstream_symbols():
    local_root = Path(__file__).resolve().parent
    saved_modules = {
        key: value
        for key, value in list(sys.modules.items())
        if key == "diffusers" or key.startswith("diffusers.")
    }
    for key in saved_modules:
        del sys.modules[key]

    filtered_path = [entry for entry in sys.path if Path(entry).resolve() != local_root.parent.resolve()]
    original_path = sys.path[:]
    sys.path = filtered_path
    importlib.invalidate_caches()

    try:
        upstream = importlib.import_module("diffusers")
        symbols = {
            "BaseOutput": upstream.utils.BaseOutput,
            "ConfigMixin": upstream.configuration_utils.ConfigMixin,
            "DiffusionPipeline": upstream.pipelines.pipeline_utils.DiffusionPipeline,
            "ImagePipelineOutput": upstream.pipelines.pipeline_utils.ImagePipelineOutput,
            "ModelMixin": upstream.models.modeling_utils.ModelMixin,
            "SchedulerMixin": upstream.schedulers.scheduling_utils.SchedulerMixin,
            "VaeImageProcessor": upstream.image_processor.VaeImageProcessor,
            "is_torch_xla_available": upstream.utils.is_torch_xla_available,
            "logging": upstream.utils.logging,
            "register_to_config": upstream.configuration_utils.register_to_config,
            "replace_example_docstring": upstream.utils.replace_example_docstring,
            "randn_tensor": upstream.utils.torch_utils.randn_tensor,
        }
    finally:
        upstream_modules = {
            key: value
            for key, value in list(sys.modules.items())
            if key == "diffusers" or key.startswith("diffusers.")
        }
        for key in upstream_modules:
            del sys.modules[key]

        sys.path = original_path
        importlib.invalidate_caches()
        sys.modules.update(saved_modules)

    return symbols


_SYMBOLS = _load_upstream_symbols()

BaseOutput = _SYMBOLS["BaseOutput"]
ConfigMixin = _SYMBOLS["ConfigMixin"]
DiffusionPipeline = _SYMBOLS["DiffusionPipeline"]
ImagePipelineOutput = _SYMBOLS["ImagePipelineOutput"]
ModelMixin = _SYMBOLS["ModelMixin"]
SchedulerMixin = _SYMBOLS["SchedulerMixin"]
VaeImageProcessor = _SYMBOLS["VaeImageProcessor"]
is_torch_xla_available = _SYMBOLS["is_torch_xla_available"]
logging = _SYMBOLS["logging"]
register_to_config = _SYMBOLS["register_to_config"]
replace_example_docstring = _SYMBOLS["replace_example_docstring"]
randn_tensor = _SYMBOLS["randn_tensor"]
