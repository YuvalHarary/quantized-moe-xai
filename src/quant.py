#!/usr/bin/env python3
"""
Multilayer perceptron whose weights and activations share one bit width.

The same architecture is built at every precision so that precision is the
only thing that differs between two networks:

  bits = 32   float weights, ReLU activations
  bits = 8, 4, 2   uniform quantization of weights (signed) and activations
               (unsigned, after ReLU) with a learned step size (LSQ)
  bits = 1    sign weights and sign activations (a binarized network)

Every layer is quantized, the output layer included, and no layer has a bias;
batch normalization follows each hidden layer and folds into a per-neuron
threshold at inference. The input is a +1/-1 vector at every precision.

Gradients pass through the rounding and sign functions by the straight-through
estimator.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Smallest value a learned step may take. The optimizer moves a step by up to
# the learning rate per update, which at 8 bit is as large as the step itself,
# so an unconstrained step can cross zero. A step that is not positive cannot
# recover: the forward pass replaces it by 1e-8, which passes no gradient, and
# the layer is left with saturated weights or constant activations. Of the
# 8-bit trees trained without this bound, 18 of 34 held at least one such
# network (21 networks; 7 of them at chance, the others silently degraded);
# no 2-bit or 4-bit network was affected. The bound is applied after every
# update and changes nothing for a step that stays above it.
STEP_FLOOR = 1e-6


def round_ste(x):
    return (x.round() - x).detach() + x


def sign_ste(x):
    """sign(x) in {-1, +1} forward; identity gradient inside [-1, 1], zero outside."""
    hard = torch.where(x > 0, 1.0, -1.0)
    soft = x.clamp(-1.0, 1.0)
    return (hard - soft).detach() + soft


class LearnedStepQuantizer(nn.Module):
    """LSQ: x -> round(clamp(x / s, qn, qp)) * s with a trainable step s."""

    def __init__(self, bits, signed):
        super().__init__()
        self.qn = -(2 ** (bits - 1)) if signed else 0
        self.qp = 2 ** (bits - 1) - 1 if signed else 2 ** bits - 1
        self.step = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("initialised", torch.tensor(False))

    def codes(self, x):
        """Integer codes of x, as an inference engine would store them."""
        return (x / self.step.clamp_min(1e-8)).clamp(self.qn, self.qp).round()

    def forward(self, x):
        if not self.training:
            # Inference: no gradient is needed, so the same values are
            # computed in place with far fewer passes over the activations.
            return (x / self.step.clamp_min(1e-8)).clamp_(self.qn, self.qp).round_().mul_(self.step.clamp_min(1e-8))
        # The step is initialised from the first training batch. The flag is
        # read only while training: reading it forces the GPU to finish its
        # queued work, which is costly when repeated on every evaluation.
        if not self.initialised:
            with torch.no_grad():
                self.step.copy_(2 * x.abs().mean() / math.sqrt(self.qp) + 1e-8)
                self.initialised.fill_(True)
        # Step-size gradient scale of the LSQ paper; N is the number of
        # weights of the layer or of activations of one example.
        count = x.numel() if x.dim() != 2 or x.shape[0] == 1 else x[0].numel()
        grad_scale = 1.0 / math.sqrt(count * self.qp)
        step = self.step.clamp_min(1e-8)
        step = (step - step * grad_scale).detach() + step * grad_scale
        return round_ste((x / step).clamp(self.qn, self.qp)) * step


class WeightQuantizer(LearnedStepQuantizer):
    def forward(self, w):
        if not self.initialised:
            with torch.no_grad():
                self.step.copy_(2 * w.abs().mean() / math.sqrt(self.qp) + 1e-8)
                self.initialised.fill_(True)
        grad_scale = 1.0 / math.sqrt(w.numel() * self.qp)
        step = self.step.clamp_min(1e-8)
        step = (step - step * grad_scale).detach() + step * grad_scale
        return round_ste((w / step).clamp(self.qn, self.qp)) * step


class QLinear(nn.Linear):
    """Bias-free linear layer with weights at the given bit width."""

    def __init__(self, in_features, out_features, bits):
        super().__init__(in_features, out_features, bias=False)
        self.bits = bits
        self.quantizer = WeightQuantizer(bits, signed=True) if 1 < bits < 32 else None
        self._cache = None

    def quantized_weight(self):
        if self.bits == 32:
            return self.weight
        if self.bits == 1:
            return sign_ste(self.weight)
        return self.quantizer(self.weight)

    def forward(self, x):
        if self.training:
            return F.linear(x, self.quantized_weight())
        # At inference the quantized weights are fixed, so they are computed
        # once and reused; recomputing them on every call dominates the cost
        # of attribution, which makes many small evaluations.
        if self._cache is None:
            with torch.no_grad():
                if self.bits == 1:
                    self._cache = torch.where(self.weight > 0, 1.0, -1.0).to(self.weight.dtype)
                else:
                    self._cache = self.quantized_weight().detach().clone()
        return F.linear(x, self._cache)

    @torch.no_grad()
    def integer_weight(self):
        """The weights as integer codes (float64), and the real value of one code."""
        if self.bits == 1:
            return torch.where(self.weight > 0, 1.0, -1.0).double(), 1.0
        return self.quantizer.codes(self.weight).double(), float(self.quantizer.step.clamp_min(1e-8))

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cache = None
        return super()._load_from_state_dict(*args, **kwargs)

    def _apply(self, fn, *args, **kwargs):
        # Moving the layer to another device or number format invalidates the cache.
        self._cache = None
        return super()._apply(fn, *args, **kwargs)


class QActivation(nn.Module):
    def __init__(self, bits):
        super().__init__()
        self.bits = bits
        self.quantizer = LearnedStepQuantizer(bits, signed=False) if 1 < bits < 32 else None

    def forward(self, x):
        if self.bits == 32:
            return F.relu(x)
        if self.bits == 1:
            # Exactly +1 or -1 at inference; the straight-through form used in
            # training can be off by one unit of rounding.
            return sign_ste(x) if self.training else torch.where(x > 0, 1.0, -1.0).to(x.dtype)
        return self.quantizer(F.relu(x))


class QMLP(nn.Module):
    """in_features -> hidden layers -> num_classes, all at one bit width.
    With no hidden layer the network is a linear classifier of the input."""

    def __init__(self, in_features, hidden_sizes, num_classes, bits):
        super().__init__()
        assert bits in (1, 2, 4, 8, 32), bits
        self.bits = bits
        layers, previous = [], in_features
        for width in hidden_sizes:
            layers += [QLinear(previous, width, bits), nn.BatchNorm1d(width), QActivation(bits)]
            previous = width
        self.hidden = nn.Sequential(*layers)
        self.out = QLinear(previous, num_classes, bits)
        # One positive scalar that turns output scores into logits. It rescales
        # all classes alike, so it changes neither the predicted class nor the
        # ranking of margins; it only calibrates the softmax used by the loss
        # and by soft gating.
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(previous))))

    def scores(self, x):
        """Raw output-layer sums, before the scalar scale."""
        return self.out(self.hidden(x))

    def forward(self, x):
        return self.scores(x) * self.log_scale.exp()

    @torch.no_grad()
    def exact_logits(self, x):
        """Logits in double precision with the output layer evaluated on
        integer codes, as integer hardware would evaluate it.

        The output score of a quantized network is an integer number of steps,
        and two classes can receive exactly the same score. Floating-point
        emulation hides this: it stores each code multiplied by a step size,
        and rounding then separates equal scores at random. Here equal scores
        give equal logits, so ties can be counted and broken by a fixed rule.
        """
        hidden = self.hidden(x)
        if self.bits == 32:
            return (self.out(hidden) * self.log_scale.exp()).double()
        weight, weight_unit = self.out.integer_weight()
        if self.bits == 1 or len(self.hidden) == 0:
            # +1/-1 activations, or (with no hidden layer) the +1/-1 input itself
            codes, unit = torch.where(hidden > 0, 1.0, -1.0).double(), 1.0
        else:
            step = float(self.hidden[-1].quantizer.step.clamp_min(1e-8))
            codes, unit = (hidden.double() / step).round(), step
        scores = codes @ weight.T                      # exact: integers well inside double precision
        return scores * (unit * weight_unit * float(self.log_scale.exp()))

    @torch.no_grad()
    def clamp_latent_weights(self):
        """Keep the latent weights of a binarized network inside the range in
        which the straight-through estimator passes a gradient."""
        if self.bits == 1:
            for module in self.modules():
                if isinstance(module, QLinear):
                    module.weight.clamp_(-1.0, 1.0)
        for module in self.modules():
            if isinstance(module, LearnedStepQuantizer):
                module.step.clamp_(min=STEP_FLOOR)


def weight_bits(model):
    """Storage of the model's weights, in bits."""
    return sum(m.weight.numel() * m.bits for m in model.modules() if isinstance(m, QLinear))
