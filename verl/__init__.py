# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import importlib
import logging
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as get_version

from packaging.version import parse as parse_version
from .protocol import DataProto
from .utils.logging_utils import set_basic_config
from .utils.device import is_npu_available

version_folder = os.path.dirname(os.path.join(os.path.abspath(__file__)))

with open(os.path.join(version_folder, "version/version")) as f:
    __version__ = f.read().strip()


set_basic_config(level=logging.WARNING)


__all__ = ["DataProto", "__version__"]

if os.getenv("VERL_USE_MODELSCOPE", "False").lower() == "true":
    import importlib

    if importlib.util.find_spec("modelscope") is None:
        raise ImportError("You are using the modelscope hub, please install modelscope by `pip install modelscope -U`")
    # Patch hub to download models from modelscope to speed up.
    from modelscope.utils.hf_util import patch_hub

    patch_hub()

if is_npu_available:
    package_name = 'transformers'
    required_version_spec = '4.51.0'
    try:
        installed_version = get_version(package_name)
        installed = parse_version(installed_version)
        required = parse_version(required_version_spec)

        if not installed >= required:
            raise ValueError(f"{package_name} version >= {required_version_spec} is required on ASCEND NPU, current version is {installed}.")
    except PackageNotFoundError as e:
        raise ImportError(
            f"package {package_name} is not installed, please run pip install {package_name}=={required_version_spec}"
        ) from e


def _install_vllm_device_and_backend_guard():
    max_nvml = os.environ.get("VERL_MAX_NVML_DEVICES", "").strip()
    dist_backend = os.environ.get("VERL_DIST_BACKEND", "").strip()
    # Strict zero-import no-op on healthy servers unless explicitly opted in.
    if not max_nvml and not dist_backend:
        return

    if max_nvml:
        try:
            import vllm.third_party.pynvml as _pynvml
        except Exception:
            _pynvml = None

        if _pynvml is not None and not getattr(_pynvml.nvmlDeviceGetCount, "_verl_fault_guarded", False):
            _orig_count = _pynvml.nvmlDeviceGetCount

            def _safe_nvml_device_count():
                cap = os.environ.get("VERL_MAX_NVML_DEVICES", "").strip()
                if cap.isdigit() and int(cap) > 0:
                    return int(cap)
                return _orig_count()

            _safe_nvml_device_count._verl_fault_guarded = True
            _pynvml.nvmlDeviceGetCount = _safe_nvml_device_count
    if dist_backend:
        try:
            import vllm.platforms.cuda as _vcuda
            _vcuda.CudaPlatformBase.dist_backend = dist_backend
            _vcuda.NvmlCudaPlatform.dist_backend = dist_backend
            _vcuda.NonNvmlCudaPlatform.dist_backend = dist_backend
        except Exception:
            pass


_install_vllm_device_and_backend_guard()
