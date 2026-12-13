"""Predictor using only material masks and the eight compact BTTP features."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    from torch import nn
except ImportError:  # Keep non-training workflows importable without PyTorch.
    torch = None
    nn = None


ARCHITECTURE = "selected_feature_predictor_v1"


@dataclass(frozen=True)
class SelectedFeatureConfig:
    architecture: str = ARCHITECTURE
    output_semantics: str = "axis_conductivity_xy_v1"
    # Material-channel compact datasets store metal, dielectric, log-k and
    # four port images.  The active model reads only metal and log-k.
    image_channels: int = 7
    descriptor_size: int = 8
    width: int = 48
    # Number of two-convolution blocks in the morphology branch.  The
    # historical default is three blocks (six Conv2d operators).
    conv_blocks: int = 3
    use_analytical_prior: bool = True
    single_material_mask: bool = True
    use_material_conductivity_channel: bool = True
    use_material_conductivity_only: bool = False
    # Keep the MLP width fixed during descriptor ablations by replacing
    # removed features with train-split means.
    masked_descriptor_features: tuple[int, ...] = ()
    descriptor_fill_values: tuple[float, ...] = ()


if nn is not None:

    class ConvBlock(nn.Module):
        def __init__(self, input_channels: int, output_channels: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 3, padding=1),
                nn.GroupNorm(4, output_channels),
                nn.SiLU(),
                nn.Conv2d(output_channels, output_channels, 3, padding=1),
                nn.GroupNorm(4, output_channels),
                nn.SiLU(),
            )

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            return self.block(values)


    class SelectedFeaturePredictor(nn.Module):
        """Two-channel CNN fused with an eight-feature descriptor MLP.

        The default image channels are conductor and dielectric masks; the
        single-mask configuration keeps only the conductor indicator (metal=1,
        dielectric=0).  Descriptor entries 0--5 are pairwise W/E/N/S
        connectivity; entries 6--7 are the logarithmic Voigt and Reuss bounds.
        In the plain configuration,
        ``prior`` is accepted only to preserve the common call signature and
        is ignored.  The paired prior configuration additionally concatenates
        its logarithm to the descriptor input and uses it as the multiplicative
        residual anchor.
        """

        def __init__(
            self, config: SelectedFeatureConfig = SelectedFeatureConfig()
        ) -> None:
            super().__init__()
            if config.architecture != ARCHITECTURE:
                raise ValueError(f"unsupported architecture {config.architecture!r}")
            if config.image_channels < 2:
                raise ValueError("at least two stored image channels are required")
            if config.descriptor_size != 8:
                raise ValueError(
                    "the selected-feature predictor requires 8 descriptors"
                )
            if config.conv_blocks < 2:
                raise ValueError("conv_blocks must be at least 2")
            self.config = config
            width = config.width
            morphology_channels = 1 if config.use_material_conductivity_only else (2 if config.use_material_conductivity_channel else (1 if config.single_material_mask else 2))
            blocks: list[nn.Module] = []
            input_channels = morphology_channels
            for index in range(config.conv_blocks):
                output_channels = width if index == 0 else 2 * width
                blocks.append(ConvBlock(input_channels, output_channels))
                # Preserve the original two downsampling operations.  Extra
                # depth therefore changes representation capacity only.
                if index < 2:
                    blocks.append(nn.MaxPool2d(2))
                input_channels = output_channels
            self.morphology = nn.Sequential(*blocks)
            self.image_pool = nn.AdaptiveAvgPool2d(1)
            descriptor_input_size = 8 + (2 if config.use_analytical_prior else 0)
            self.descriptor_branch = nn.Sequential(
                nn.Linear(descriptor_input_size, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, width),
                nn.SiLU(),
            )
            self.conductivity_head = nn.Sequential(
                nn.Linear(3 * width, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, 2),
            )

        def forward(
            self,
            image: torch.Tensor,
            descriptor: torch.Tensor,
            prior: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            if image.ndim != 4 or image.shape[1] < 2:
                raise ValueError("image must have shape (batch, channels>=2, H, W)")
            if descriptor.ndim != 2 or descriptor.shape[1] != 8:
                raise ValueError("descriptor must have shape (batch, 8)")
            if self.config.use_material_conductivity_only:
                morphology_input = image[:, 2:3]
            elif self.config.use_material_conductivity_channel:
                morphology_input = image[:, [0, 2]]
            else:
                material_channels = 1 if self.config.single_material_mask else 2
                morphology_input = image[:, :material_channels]
            image_vector = self.image_pool(
                self.morphology(morphology_input)
            ).flatten(1)
            descriptor_input = descriptor
            if self.config.masked_descriptor_features:
                if len(self.config.descriptor_fill_values) != 8:
                    raise ValueError(
                        "descriptor_fill_values must contain all eight values"
                    )
                descriptor_input = descriptor.clone()
                indices = self.config.masked_descriptor_features
                fill = descriptor.new_tensor(self.config.descriptor_fill_values)
                descriptor_input[:, indices] = fill[list(indices)]
            if self.config.use_analytical_prior:
                if prior is None or prior.ndim != 2 or prior.shape[1] != 2:
                    raise ValueError("prior must have shape (batch, 2)")
                descriptor_input = torch.cat(
                    (descriptor, torch.log(torch.clamp(prior, min=1e-8))), dim=1
                )
            descriptor_vector = self.descriptor_branch(descriptor_input)
            residual = self.conductivity_head(
                torch.cat((image_vector, descriptor_vector), dim=1)
            )
            conductivity = torch.exp(torch.clamp(residual, min=-12.0, max=12.0))
            if self.config.use_analytical_prior:
                conductivity = prior * conductivity
            return {"conductivity": conductivity, "residual": residual}
