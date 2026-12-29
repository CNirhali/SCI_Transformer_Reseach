"""SCILU: Sparse Capped Integral Linear Unit research package."""

from scilu.activations import (
    ACTIVATION_REGISTRY,
    SCILU,
    S4,
    ReLUSquared,
    TeLU,
    XIELU,
    build_activation,
    get_param_groups_no_wd,
    scilu_analytic_forward,
    scilu_functional,
)
from scilu.model import (
    MODEL_PRESETS,
    LlamaStyleConfig,
    LlamaStyleLM,
    RMSNorm,
    TransformerMLP,
)
from scilu.peft import enable_activation_peft, peft_parameter_summary
from scilu.quantization import (
    quantize_fp8_e4m3_sim,
    quantize_int8_per_channel,
    quantize_int8_per_tensor,
    quantize_mxfp4_sim,
)
from scilu.cuda_kernel import CUDA_KERNEL_AVAILABLE, scilu_cuda_forward
from scilu.triton_kernel import TRITON_AVAILABLE, scilu_fused

__version__ = "0.1.0"

__all__ = [
    "SCILU",
    "XIELU",
    "TeLU",
    "ReLUSquared",
    "S4",
    "ACTIVATION_REGISTRY",
    "build_activation",
    "get_param_groups_no_wd",
    "scilu_functional",
    "scilu_analytic_forward",
    "scilu_fused",
    "scilu_cuda_forward",
    "CUDA_KERNEL_AVAILABLE",
    "TRITON_AVAILABLE",
    "RMSNorm",
    "TransformerMLP",
    "LlamaStyleConfig",
    "LlamaStyleLM",
    "MODEL_PRESETS",
    "enable_activation_peft",
    "peft_parameter_summary",
    "quantize_int8_per_tensor",
    "quantize_int8_per_channel",
    "quantize_fp8_e4m3_sim",
    "quantize_mxfp4_sim",
]
