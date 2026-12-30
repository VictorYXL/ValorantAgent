"""One causal visual action model shared by the entire goal vocabulary."""

import torch
from torch import nn
from torch.nn import functional as F


class Patches(nn.Module):
    """Preserve fine detail and learn shared spatial pooling over a full image."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, width, 6, 4, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.SiLU(),
        )
        self.reduce = nn.Sequential(
            nn.Flatten(2),
            nn.Linear(13 * 24, 12, bias=False),
            nn.Flatten(),
            nn.LayerNorm(12 * width * 2),
            nn.Dropout(0.25),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.conv(x))


class ContrastStem(nn.Module):
    """Convolutions emphasizing local contrast equally across the entire image."""

    def __init__(self, width):
        super().__init__()
        self.kernel = nn.Conv2d(3, width, 6, 4, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.kernel.weight
        return F.conv2d(x, w - w.mean((2, 3), keepdim=True), stride=4, padding=1)


class Detail(nn.Module):
    """Pool a stride-eight feature grid using learned spatial weights."""

    def __init__(self, width, normalized):
        super().__init__()
        self.conv = nn.Sequential(
            ContrastStem(width),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.SiLU(),
            nn.Conv2d(width * 2, width * 2, 3, 1, 1, groups=4, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.SiLU(),
        )
        self.normalized = normalized
        self.pool = nn.Linear(27 * 48, 12, bias=False)
        self.reduce = nn.Sequential(nn.Flatten(), nn.LayerNorm(12 * width * 2), nn.Dropout(0.15))

    def summary(self, x: torch.Tensor) -> torch.Tensor:
        patches = x.flatten(2)
        if self.normalized:
            weights = F.softmax(self.pool.weight * 16.0, dim=-1)
            features = F.linear(patches - patches.mean(-1, keepdim=True), weights)
        else:
            features = self.pool(patches)
        return self.reduce(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.summary(self.conv(x))


class Spatial(Detail):
    """Full-frame features with local keys for cross-attention."""

    def __init__(self, width, contrast=False):
        super().__init__(width, True)
        if not contrast:
            self.conv[0] = nn.Conv2d(3, width, 6, 4, 1, bias=False)
        self.local = nn.Sequential(
            nn.Conv2d(width * 2, width * 2, 3, 1, 1, groups=4, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.SiLU(),
            nn.Conv2d(width * 2, 16, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.conv(x)
        return torch.cat((self.summary(grid), self.local(grid).flatten(1)), 1)


def position_values():
    y, x = torch.meshgrid(
        torch.linspace(-1 + 1 / 27, 1 - 1 / 27, 27),
        torch.linspace(-1 + 1 / 48, 1 - 1 / 48, 48),
        indexing="ij",
    )
    xy = torch.stack((x.flatten(), y.flatten()), 1)
    p = xy * 3.14159265
    return torch.cat((xy, xy.square(), p.sin(), p.cos(), (p * 2).sin(), (p * 2).cos()), 1)


class Policy(nn.Module):
    """Encode full frames with a recurrent state, previous action and optional visual reference."""

    def __init__(
        self,
        field_sizes,
        key_count,
        hidden=128,
        width=32,
        vision_type="coarse",
        visual_scale=1.0,
        reference=False,
        recurrent_only=False,
        modulation=1.0,
    ):
        super().__init__()
        self.recurrent_only = recurrent_only
        self.gain = float(modulation)
        self.reference = reference
        self.hidden = hidden + (129 if reference else 0)
        self.key_count = key_count
        self.register_buffer("offset", torch.tensor([0, *field_sizes[:-1]]).cumsum(0))
        self.tokens = nn.Embedding(sum(field_sizes), 16)
        self.command = nn.Sequential(nn.Linear(len(field_sizes) * 16, 48), nn.LayerNorm(48))
        self.visual_scale = float(visual_scale)
        self.spatial = vision_type in ("spatial", "spatial_contrast")
        self._summary = 12 * width * 2
        self.query = nn.Identity()
        self.register_buffer("position", torch.empty(0), persistent=False)
        if self.spatial:
            self.encoder = Spatial(width, contrast=vision_type == "spatial_contrast")
            dim = self._summary
            self.query = nn.Linear(48, 16)
            self.position = position_values()
        elif vision_type == "patch":
            self.encoder = Patches(width)
            dim = 12 * width * 2
        elif vision_type in ("fine", "contrast"):
            self.encoder = Detail(width, vision_type == "fine")
            dim = 12 * width * 2
        elif vision_type == "coarse":
            layers = []
            channels = 3
            for i, out in enumerate((width, width, width * 2, width * 2, width * 3)):
                stride = 4 if i == 0 else 2
                layers.extend(
                    [
                        nn.Conv2d(channels, out, stride + 2, stride, 1, bias=False),
                        nn.GroupNorm(4, out),
                        nn.SiLU(),
                    ]
                )
                channels = out
            self.encoder = nn.Sequential(*layers)
            dim = channels * 3 * 6
        else:
            raise ValueError(f"Unknown encoder {vision_type}")
        self.project = nn.Sequential(nn.Flatten(), nn.Linear(dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.modulation = nn.Linear(48, 128)
        extra = 12 if self.spatial else 0
        self.memory = nn.GRU(
            (256 if reference else 128) + 48 + key_count + 2 + extra, hidden, batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden if self.recurrent_only else hidden + 128 + 48, hidden),
            nn.SiLU(),
            nn.Linear(hidden, key_count + 5),
        )

    def vision(self, rgb: torch.Tensor) -> torch.Tensor:
        x = rgb.permute(0, 3, 1, 2).float() * (1.0 / 127.5) - 1.0
        z = self.encoder(x)
        if self.spatial:
            return torch.cat((self.project(z[:, : self._summary]), z[:, self._summary :]), 1)
        return self.project(z)

    def attention(self, features: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # The same goal query attends over all patches for every command.
        b, t = features.size(0), features.size(1)
        keys = features[:, :, 128:].reshape(b * t, 16, -1)
        query = self.query(context).unsqueeze(1).expand(b, t, 16)
        logits = torch.bmm(query.reshape(b * t, 1, 16), keys).reshape(b, t, -1)
        return logits * 0.25

    def goal(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tokens(ids + self.offset) * ids.ne(0).unsqueeze(-1)
        return self.command(x.flatten(1))

    def sequence(
        self, features: torch.Tensor, ids: torch.Tensor, previous: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.goal(ids) * self.gain
        v = (
            features[:, :, :128]
            * self.visual_scale
            * (1.0 + self.modulation(context).tanh().unsqueeze(1))
        )
        cmd = context.unsqueeze(1).expand(-1, features.size(1), -1)
        if self.spatial:
            scores = self.attention(features, context)
            pooled = torch.matmul(scores.softmax(-1), self.position)
            cmd = torch.cat([cmd, pooled * 2.0], dim=-1)
        if self.reference:
            # Retain a learned summary of the first observation across calls.
            # This state is independent of the task vocabulary and trajectory length.
            anchor = torch.where(state[:, :, -1:] > 0, state[:, :, -129:-1], v[:, 0:1].transpose(0, 1))
            diff = v - anchor.transpose(0, 1)
            x = torch.cat([v, cmd, previous, diff], dim=-1)
            out, memory = self.memory(x, state[:, :, :-129].contiguous())
            state = torch.cat([memory, anchor, torch.ones_like(anchor[:, :, :1])], dim=-1)
        else:
            x = torch.cat([v, cmd, previous], dim=-1)
            out, state = self.memory(x, state)
        z = out if self.recurrent_only else torch.cat([out, v, cmd[:, :, :48]], dim=-1)
        return self.head(z), state

    def forward(
        self, rgb: torch.Tensor, ids: torch.Tensor, previous: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.vision(rgb).unsqueeze(1)
        raw, state = self.sequence(features, ids, previous.unsqueeze(1), state)
        return raw[:, 0], state
