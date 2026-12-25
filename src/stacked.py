#!/usr/bin/env python3
"""
Train every classifier of the tree at once, as one stacked network.

The classifiers of the tree share one architecture and differ only in their
number of classes, so their weights can be stacked along a leading "node"
axis and trained in a single process with batched matrix products. Each node
still sees its own reads, draws its own class-balanced batches, has its own
batch-normalization statistics and its own quantizer step sizes, and its loss
is added to the others without any shared term, so every node receives exactly
the gradient it would receive if trained alone. The stacking changes the
speed, not the method: the GPU does a few large operations per step instead of
many small ones.

After training, each node is unpacked into an ordinary QMLP, so evaluation,
attribution and checkpoints are the same as for per-node training.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from quant import QMLP, STEP_FLOOR, LearnedStepQuantizer, round_ste, sign_ste

EPS = 1e-5        # batch-norm epsilon, as nn.BatchNorm1d
MOMENTUM = 0.1    # batch-norm running-statistics momentum, as nn.BatchNorm1d


def _scaled(step, grad_scale):
    """`step` forward, with its gradient multiplied by grad_scale (LSQ)."""
    step = step.clamp_min(1e-8)
    return (step - step * grad_scale).detach() + step * grad_scale


class StackedQMLP(nn.Module):
    def __init__(self, in_features, hidden_sizes, class_counts, bits):
        super().__init__()
        self.bits = bits
        self.nodes = len(class_counts)
        self.hidden_sizes = list(hidden_sizes)
        self.class_counts = list(class_counts)
        self.max_classes = max(class_counts)
        sizes = [in_features] + self.hidden_sizes + [self.max_classes]
        self.weights = nn.ParameterList()
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            bound = 1.0 / math.sqrt(fan_in)                      # nn.Linear's default range
            self.weights.append(nn.Parameter(torch.empty(self.nodes, fan_out, fan_in).uniform_(-bound, bound)))
        self.gamma = nn.ParameterList([nn.Parameter(torch.ones(self.nodes, 1, h)) for h in self.hidden_sizes])
        self.beta = nn.ParameterList([nn.Parameter(torch.zeros(self.nodes, 1, h)) for h in self.hidden_sizes])
        for i, h in enumerate(self.hidden_sizes):
            self.register_buffer(f"running_mean_{i}", torch.zeros(self.nodes, 1, h))
            self.register_buffer(f"running_var_{i}", torch.ones(self.nodes, 1, h))
        self.register_buffer("batches", torch.tensor(0))
        self.log_scale = nn.Parameter(torch.full((self.nodes, 1, 1), math.log(1.0 / math.sqrt(sizes[-2]))))
        valid = torch.zeros(self.nodes, self.max_classes, dtype=torch.bool)
        for n, count in enumerate(class_counts):
            valid[n, :count] = True
        self.register_buffer("valid", valid)
        self.quantized = 1 < bits < 32
        if self.quantized:
            self.w_qn, self.w_qp = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
            self.a_qp = 2 ** bits - 1
            self.w_step = nn.ParameterList([nn.Parameter(torch.ones(self.nodes, 1, 1)) for _ in self.weights])
            self.a_step = nn.ParameterList([nn.Parameter(torch.ones(self.nodes, 1, 1)) for _ in self.hidden_sizes])
            self.register_buffer("w_initialised", torch.tensor(False))
            self.register_buffer("a_initialised", torch.zeros(len(self.hidden_sizes), dtype=torch.bool))
        # Plain Python copies of the two flags above. Reading a flag held on
        # the GPU forces it to finish its queued work on every step.
        self._w_ready = False
        self._a_ready = [False] * len(self.hidden_sizes)

    def _weight(self, layer):
        w = self.weights[layer]
        if self.bits == 32:
            return w
        if self.bits == 1:
            return sign_ste(w)
        if not self._w_ready:
            self._w_ready = True
            with torch.no_grad():
                for i, weight in enumerate(self.weights):
                    # The output layer is padded to the widest node; only a
                    # node's real rows set its initial step.
                    if i == len(self.weights) - 1:
                        mean = torch.stack([weight[n, :c].abs().mean() for n, c in enumerate(self.class_counts)])
                    else:
                        mean = weight.abs().mean(dim=(1, 2))
                    self.w_step[i].copy_((2 * mean / math.sqrt(self.w_qp) + 1e-8).view(-1, 1, 1))
                self.w_initialised.fill_(True)
        rows = self.class_counts if layer == len(self.weights) - 1 else None
        count = w.shape[2] * (w.shape[1] if rows is None else 1)
        if rows is None:
            grad_scale = 1.0 / math.sqrt(count * self.w_qp)
        else:
            grad_scale = (1.0 / torch.sqrt(torch.tensor(rows, device=w.device, dtype=w.dtype) * count * self.w_qp)).view(-1, 1, 1)
        step = _scaled(self.w_step[layer], grad_scale)
        return round_ste((w / step).clamp(self.w_qn, self.w_qp)) * step

    def _activation(self, layer, x):
        if self.bits == 32:
            return F.relu(x)
        if self.bits == 1:
            return sign_ste(x)
        x = F.relu(x)
        if not self._a_ready[layer]:
            self._a_ready[layer] = True
            with torch.no_grad():
                self.a_step[layer].copy_((2 * x.abs().mean(dim=(1, 2)) / math.sqrt(self.a_qp) + 1e-8).view(-1, 1, 1))
                self.a_initialised[layer] = True
        step = _scaled(self.a_step[layer], 1.0 / math.sqrt(x.shape[2] * self.a_qp))
        return round_ste((x / step).clamp(0, self.a_qp)) * step

    def forward(self, x):
        """x: [nodes, batch, in_features] of +1/-1 -> logits [nodes, batch, max_classes],
        with the classes a node does not have set to -inf."""
        for i in range(len(self.hidden_sizes)):
            x = torch.bmm(x, self._weight(i).transpose(1, 2))
            mean_buf, var_buf = getattr(self, f"running_mean_{i}"), getattr(self, f"running_var_{i}")
            if self.training:
                mean = x.mean(dim=1, keepdim=True)
                var = x.var(dim=1, unbiased=False, keepdim=True)
                with torch.no_grad():
                    count = x.shape[1]
                    mean_buf.mul_(1 - MOMENTUM).add_(MOMENTUM * mean)
                    var_buf.mul_(1 - MOMENTUM).add_(MOMENTUM * var * count / (count - 1))
            else:
                mean, var = mean_buf, var_buf
            x = (x - mean) / torch.sqrt(var + EPS) * self.gamma[i] + self.beta[i]
            x = self._activation(i, x)
        if self.training:
            with torch.no_grad():
                self.batches += 1
        logits = torch.bmm(x, self._weight(len(self.hidden_sizes)).transpose(1, 2)) * self.log_scale.exp()
        return logits.masked_fill(~self.valid.unsqueeze(1), float("-inf"))

    @torch.no_grad()
    def clamp_latent_weights(self):
        if self.bits == 1:
            for weight in self.weights:
                weight.clamp_(-1.0, 1.0)
        if self.quantized:
            # Keep every learned step positive (see quant.STEP_FLOOR).
            for step in list(self.w_step) + list(self.a_step):
                step.clamp_(min=STEP_FLOOR)

    @torch.no_grad()
    def unstack(self, node):
        """Node `node` as an ordinary QMLP with the same function."""
        classes = self.class_counts[node]
        model = QMLP(self.weights[0].shape[2], self.hidden_sizes, classes, self.bits).to(self.weights[0].device)
        state = model.state_dict()
        for i in range(len(self.hidden_sizes)):
            state[f"hidden.{3 * i}.weight"] = self.weights[i][node].clone()
            state[f"hidden.{3 * i + 1}.weight"] = self.gamma[i][node, 0].clone()
            state[f"hidden.{3 * i + 1}.bias"] = self.beta[i][node, 0].clone()
            state[f"hidden.{3 * i + 1}.running_mean"] = getattr(self, f"running_mean_{i}")[node, 0].clone()
            state[f"hidden.{3 * i + 1}.running_var"] = getattr(self, f"running_var_{i}")[node, 0].clone()
            state[f"hidden.{3 * i + 1}.num_batches_tracked"] = self.batches.clone()
            if self.quantized:
                state[f"hidden.{3 * i}.quantizer.step"] = self.w_step[i][node].reshape(()).clone()
                state[f"hidden.{3 * i}.quantizer.initialised"] = torch.tensor(True)
                state[f"hidden.{3 * i + 2}.quantizer.step"] = self.a_step[i][node].reshape(()).clone()
                state[f"hidden.{3 * i + 2}.quantizer.initialised"] = torch.tensor(True)
        last = len(self.hidden_sizes)
        state["out.weight"] = self.weights[last][node, :classes].clone()
        if self.quantized:
            state["out.quantizer.step"] = self.w_step[last][node].reshape(()).clone()
            state["out.quantizer.initialised"] = torch.tensor(True)
        state["log_scale"] = self.log_scale[node].reshape(()).clone()
        model.load_state_dict(state)
        return model.eval()


class SharedTrunkStack(nn.Module):
    """A tree whose networks share their first layer.

    Almost all the weights of a small network sit in its first layer, which
    maps the 1024 input bits to the first hidden units, and in a tree every
    network has its own. Here one such layer (the trunk) serves all networks
    and each keeps only a small head of its own, which divides the storage by
    about the number of networks. A read's trunk output is computed once and
    reused by every head evaluated for that read.

    Unstacked, each node is an ordinary QMLP whose first layer happens to hold
    the same weights as every other node's, so evaluation and attribution
    need no change; only the storage is counted differently.
    """

    def __init__(self, in_features, trunk_width, head_hidden, class_counts, bits):
        super().__init__()
        from quant import QActivation, QLinear
        self.bits = bits
        self.nodes = len(class_counts)
        self.trunk_width = trunk_width
        self.class_counts = list(class_counts)
        self.trunk = QLinear(in_features, trunk_width, bits)
        self.trunk_norm = nn.BatchNorm1d(trunk_width)
        self.trunk_act = QActivation(bits)
        self.heads = StackedQMLP(trunk_width, head_hidden, class_counts, bits)
        self.max_classes = self.heads.max_classes

    def forward(self, x):
        nodes, batch, features = x.shape
        h = self.trunk_act(self.trunk_norm(self.trunk(x.reshape(nodes * batch, features))))
        return self.heads(h.view(nodes, batch, -1))

    @torch.no_grad()
    def clamp_latent_weights(self):
        if self.bits == 1:
            self.trunk.weight.clamp_(-1.0, 1.0)
        for module in (self.trunk, self.trunk_act):
            if isinstance(module.quantizer, LearnedStepQuantizer):
                module.quantizer.step.clamp_(min=STEP_FLOOR)
        self.heads.clamp_latent_weights()

    @torch.no_grad()
    def unstack(self, node):
        head = self.heads.unstack(node)                      # QMLP: trunk_width -> head hidden -> classes
        hidden = [self.trunk_width] + self.heads.hidden_sizes
        model = QMLP(self.trunk.in_features, hidden, self.class_counts[node], self.bits).to(self.trunk.weight.device)
        state = model.state_dict()
        for name, module in (("hidden.0", self.trunk), ("hidden.1", self.trunk_norm), ("hidden.2", self.trunk_act)):
            for key, value in module.state_dict().items():
                state[f"{name}.{key}"] = value.clone()
        for key, value in head.state_dict().items():
            if key.startswith("hidden."):
                index, rest = key.split(".", 2)[1:]
                state[f"hidden.{int(index) + 3}.{rest}"] = value.clone()
            else:
                state[key] = value.clone()                   # out.* and log_scale
        model.load_state_dict(state)
        return model.eval()


class StackedSampler:
    """Class-balanced draws for every node at once."""

    def __init__(self, subsets, max_classes, generator):
        device = subsets[0][0].device
        nodes = len(subsets)
        self.counts = torch.zeros(nodes, max_classes, dtype=torch.long, device=device)
        self.starts = torch.zeros(nodes, max_classes, dtype=torch.long, device=device)
        self.classes = torch.zeros(nodes, 1, device=device)
        pieces, offset = [], 0
        for n, (index, labels, classes) in enumerate(subsets):
            order = torch.argsort(labels, stable=True)
            counts = torch.bincount(labels, minlength=classes)
            assert int(counts.min()) > 0, f"node {n}: a class has no read"
            self.counts[n, :classes] = counts
            self.starts[n, :classes] = offset + torch.cumsum(counts, 0) - counts
            self.classes[n] = classes
            pieces.append(index[order])
            offset += len(index)
        self.index = torch.cat(pieces)
        self.generator = generator
        self.nodes = nodes

    def draw(self, batch_size):
        device = self.index.device
        cls = (torch.rand(self.nodes, batch_size, device=device, generator=self.generator) * self.classes).long()
        cls = torch.minimum(cls, self.classes.long() - 1)
        count = self.counts.gather(1, cls)
        offset = (torch.rand(self.nodes, batch_size, device=device, generator=self.generator) * count).long()
        offset = torch.minimum(offset, count - 1)
        return self.index[self.starts.gather(1, cls) + offset], cls


def train_stacked(data, train_subsets, val_subsets, args, seed, log=print):
    """train_subsets / val_subsets: per node, (read_index, local_labels, num_classes).
    Returns ([QMLP per node], [best validation accuracy per node])."""
    device = data.device
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    class_counts = [classes for _, _, classes in train_subsets]
    trunk = getattr(args, "trunk", 0)
    if trunk:
        model = SharedTrunkStack(1024, trunk, args.head_hidden, class_counts, args.bits).to(device)
    else:
        model = StackedQMLP(1024, args.hidden, class_counts, args.bits).to(device)
    sampler = StackedSampler(train_subsets, model.max_classes, generator)
    val_sampler = StackedSampler(val_subsets, model.max_classes,
                                 torch.Generator(device=device).manual_seed(seed + 1))
    val_index, val_target = val_sampler.draw(args.val_reads)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.steps,
                                                   pct_start=0.05, anneal_strategy="cos")
    nodes = model.nodes
    best_acc = torch.full((nodes,), -1.0, device=device)
    best_state = None

    def unpack(index):
        return data.unpack(index.reshape(-1)).view(index.shape[0], index.shape[1], -1)

    for step in range(1, args.steps + 1):
        model.train()
        index, target = sampler.draw(args.batch_size)
        logits = model(unpack(index))
        loss = F.cross_entropy(logits.view(-1, model.max_classes), target.view(-1), reduction="none")
        loss = loss.view(nodes, -1).mean(1).sum()       # independent nodes: per-node mean, summed
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        model.clamp_latent_weights()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            correct = torch.zeros(nodes, device=device)
            with torch.no_grad():
                for start in range(0, val_index.shape[1], 8192):
                    chunk = slice(start, start + 8192)
                    pred = model(unpack(val_index[:, chunk])).argmax(2)
                    correct += (pred == val_target[:, chunk]).float().sum(1)
            acc = correct / val_index.shape[1]
            if trunk:
                # The first layer is shared, so nodes cannot keep different
                # steps: the whole tree is kept at its best mean accuracy.
                if best_state is None or acc.mean() > best_acc.mean():
                    best_acc = acc.clone()
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                log(f"step {step:>6}  loss/node {loss.item() / nodes:.4f}  mean val {acc.mean().item():.4f}")
                continue
            improved = acc > best_acc
            best_acc = torch.where(improved, acc, best_acc)
            state = model.state_dict()
            if best_state is None:
                best_state = {k: v.detach().clone() for k, v in state.items()}
            else:
                for name, value in state.items():
                    if value.dim() >= 1 and value.shape[0] == nodes and name != "a_initialised":
                        best_state[name][improved] = value[improved]
                    else:
                        best_state[name] = value.detach().clone()
            log(f"step {step:>6}  loss/node {loss.item() / nodes:.4f}  mean val {acc.mean().item():.4f}")
    model.load_state_dict(best_state)
    model.eval()
    return [model.unstack(n) for n in range(nodes)], best_acc.tolist(), (model, val_index, val_target)
