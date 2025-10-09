import torch
import torch.nn as nn

from physicsnemo.metrics.general.mse import mse
from physicsnemo.models.fno.fno import FNO

import torch



class FNOwithGeom(FNO):
    def __init__(self, *args, param_dims=None, geom_hidden_dim=None, **kwargs):
        super().__init__(*args, **kwargs)

        hidden_dim = geom_hidden_dim or self.spec_encoder.fno_width

        self.model_config = {
            "param_dims": param_dims,
            "geom_hidden_dim": geom_hidden_dim,
            "fno_width": self.spec_encoder.fno_width,  # example from base class
            **{f"fno_arg_{i}": arg for i, arg in enumerate(args)},
            **kwargs  # includes other named FNO args
        }

        if param_dims is not None:
            self.geo_embed = nn.Sequential(
                nn.Linear(param_dims, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
        else:
            self.geo_embed = None

    def forward(self, x: torch.Tensor, geom_params: torch.Tensor = None, mass_flow: torch.Tensor = None) -> torch.Tensor:
        y_latent = self.spec_encoder(x)

        if self.geo_embed is not None and geom_params is not None:
            if mass_flow is not None:
                if mass_flow.ndim == 0:
                    batch_size = geom_params.shape[0]
                    mass_flow = mass_flow.expand(batch_size).unsqueeze(-1)
                elif mass_flow.ndim == 1:
                    mass_flow = mass_flow.unsqueeze(-1)

                geom_input = torch.cat([geom_params, mass_flow], dim=-1)
            else:
                geom_input = geom_params

            emb = self.geo_embed(geom_input)
            while len(emb.shape) < len(y_latent.shape):
                emb = emb.unsqueeze(-1)

            y_latent = y_latent + emb

        y_latent, y_shape = self.spec_encoder.grid_to_points(y_latent)
        y = self.decoder_net(y_latent)
        y = self.spec_encoder.points_to_grid(y, y_shape)
        return y
