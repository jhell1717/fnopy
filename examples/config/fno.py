from dataclasses import dataclass

@dataclass
class FNOConfig:
    name: str='FNO'
    in_channels: int = 6
    out_channels: int = 6
    decoder_layers: int = 1
    decoder_layer_size: int = 32
    dimension: int = 2
    latent_channels: int = 64
    num_fno_layers: int = 16
    num_fno_modes: int = 16
    padding: int = 9
    param_dims: int = 19