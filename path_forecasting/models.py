"""PATH and the matched baselines. Only historical inputs enter forward()."""

from types import SimpleNamespace

import torch
from torch import nn

from .channel_encoder import ChannelLocalEncoder
from .probabilistic_imputer import (
    ProbabilisticChannelLocalImputer,
    forecast_samples,
    settings,
)

MAIN = ("saits", "units", "path")
ABLATION = ("saits_no_residual", "units_no_residual", "path_no_residual")
SUITES = {
    "main": MAIN,
    "ablation": ABLATION,
    "six": ABLATION + MAIN,
    "deterministic": ("deterministic", "path"),
}


def imputer_kind(method):
    return "saits" if method in {"saits", "saits_no_residual"} else "units"


class DifferentiableImputer(nn.Module):
    def __init__(self, kind, length, channels, options):
        super().__init__()
        self.kind = kind
        if kind == "saits":
            from pypots.nn.modules.saits import BackboneSAITS

            self.core = BackboneSAITS(n_steps=length, n_features=channels, **options)
            self.register_buffer("attention_mask", (1 - torch.eye(length)).unsqueeze(0))
        elif kind == "units":
            from .vendor.UniTS import Model

            task = {
                "dataset": "ett",
                "task_name": "imputation",
                "enc_in": channels,
                "seq_len": length,
            }
            self.core = Model(
                SimpleNamespace(**options), [("imputation", task)], pretrain=False
            )
        else:
            raise ValueError(kind)

    def forward(self, observed, mask):
        if self.kind == "saits":
            prediction = self.core(observed, mask, self.attention_mask)[2]
        else:
            prediction = self.core(observed, None, mask=mask, task_id=0, task_name="imputation")
        return torch.where(mask.bool(), observed, prediction)


class ResidualForecastHead(nn.Module):
    """Identical channel-shared head for all methods; only common history inputs."""

    def __init__(self, length, horizon, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * length, width), nn.GELU(), nn.Linear(width, horizon))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, observed, mask, gap, linear):
        x = torch.stack((observed, mask, gap, linear), -1)
        x = x.permute(0, 2, 1, 3).flatten(2)
        return self.net(x).transpose(1, 2)


class MissingHistoryForecastSystem(nn.Module):
    def __init__(self, cfg, method, channels, warmup_state):
        super().__init__()
        if method not in SUITES["six"] and method != "deterministic":
            raise ValueError(method)
        self.uses_probabilistic_history = method in {"path", "path_no_residual"}
        self.uses_history_adapter = self.uses_probabilistic_history or method == "deterministic"
        self.opts = settings(cfg)
        length = cfg["data"]["context_length"]
        self.horizon = cfg["data"]["prediction_length"]
        kind = imputer_kind(method)
        self.imputer = DifferentiableImputer(kind, length, channels, cfg["imputer_options"][kind])
        self.imputer.load_state_dict(warmup_state)
        if self.uses_history_adapter:
            self.imputer.requires_grad_(False).eval()
        if self.uses_probabilistic_history:
            self.distribution_model = ProbabilisticChannelLocalImputer(
                channels=channels,
                context_length=length,
                distribution_settings=self.opts,
                **cfg.get("channel_local_imputer", {}),
            )
        elif self.uses_history_adapter:
            self.deterministic_adapter = ChannelLocalEncoder(
                channels=channels, context_length=length, **cfg.get("channel_local_imputer", {})
            )
        self.residual = None
        if method not in ABLATION:
            # Independent stream: same head initialization across architectures,
            # and constructing a head does not change the paired model's RNG.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(cfg["training_seed"]) + 9001)
                self.residual = ResidualForecastHead(
                    length, self.horizon, cfg["forecast_training"]["residual_width"]
                )

    def train(self, mode=True):
        super().train(mode)
        if self.uses_history_adapter:
            self.imputer.eval()
        return self

    def forward(self, observed, mask, gap, linear, starts, backbone, *, split, epoch=0):
        dist, correction = None, None
        if self.uses_history_adapter:
            with torch.no_grad():
                base = self.imputer(observed, mask)
            if self.uses_probabilistic_history:
                dist = self.distribution_model.distribution(observed, base, mask, gap)
                history = dist.sample(
                    starts,
                    count=self.opts["train_samples"]
                    if self.training
                    else self.opts["eval_samples"],
                    seed=self.opts["sampling_seed"],
                    split=split,
                    epoch=epoch if self.training else 0,
                )
                mean, correction = dist.mean, dist.correction
            else:
                mean, correction = self.deterministic_adapter(observed, base, mask, gap)
                history = mean
        else:
            mean = self.imputer(observed, mask)
            history = mean
        prediction = forecast_samples(
            backbone,
            history,
            self.horizon,
            batch_size=self.opts["forecast_batch_size"],
            checkpoint_grad=self.opts["checkpoint_forecast"],
        )
        if self.residual is not None:
            prediction = prediction + self.residual(observed, mask, gap, linear)
        return prediction, mean, dist, correction


def predict_batch(system, backbone, batch, split, epoch=0):
    return system(
        batch["context_observed"],
        batch["observed_mask"],
        batch["time_gap"],
        batch["context_filled"],
        batch["window_start"],
        backbone,
        split=split,
        epoch=epoch,
    )


def masked_mse(prediction, target, mask):
    return ((prediction - target).square() * mask).sum() / mask.sum().clamp_min(1)


def objective(cfg, prediction, mean, dist, correction, batch):
    future = masked_mse(prediction, batch["future"], batch["future_observed_mask"])
    missing = 1 - batch["observed_mask"]
    reconstruction = masked_mse(mean, batch["context_true"], missing)
    loss = future + cfg["forecast_training"]["reconstruction_weight"] * reconstruction
    nll = future.new_zeros(())
    correction_penalty = future.new_zeros(())
    if dist is not None:
        nll = dist.nll(batch["context_true"])
        loss = loss + cfg["probabilistic_history"]["nll_weight"] * nll
    if correction is not None:
        correction_penalty = masked_mse(correction, torch.zeros_like(correction), missing)
        loss = loss + cfg["forecast_training"]["correction_weight"] * correction_penalty
    return loss, {
        "future_mse": future,
        "reconstruction_mse": reconstruction,
        "nll": nll,
        "correction_penalty": correction_penalty,
    }
