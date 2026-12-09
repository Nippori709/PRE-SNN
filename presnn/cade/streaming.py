"""CPU reference for online PRE-SNN inference using packed CADE caches.

Only the arriving RF block is passed into the first-convolution ROI update;
previous pooled spike activations and convolutional preactivations are retained
for the deeper convolutions. GroupNorm, LIF, pooling and the decision head
are evaluated at every continuing observation step.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import torch


_F32 = ctypes.POINTER(ctypes.c_float)
_U32 = ctypes.POINTER(ctypes.c_uint32)
_U64 = ctypes.POINTER(ctypes.c_uint64)


class PackedCADE:
    """Load the reference C++ implementation of packed deep-convolution reuse."""
    def __init__(self, shared_library: str | Path):
        self.native = ctypes.CDLL(str(Path(shared_library).resolve()))
        self.update = self.native.cade_packed_ternary_output_owned_f32
        self.update.argtypes = [
            _F32, _F32, _F32, _F32, _U32,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _U64,
        ]
        self.update.restype = ctypes.c_int

    def apply(self, inputs, weights, weights_half, preactivation, previous_pool):
        inputs = np.ascontiguousarray(inputs, dtype=np.float32)
        batch, channels, length = inputs.shape
        outputs = weights.shape[0]
        if not preactivation.flags.c_contiguous or not previous_pool.flags.c_contiguous:
            raise ValueError('CADE caches must be contiguous arrays')
        counter = (ctypes.c_uint64 * 6)()
        rc = self.update(
            inputs.ctypes.data_as(_F32),
            weights.ctypes.data_as(_F32),
            weights_half.ctypes.data_as(_F32),
            preactivation.ctypes.data_as(_F32),
            previous_pool.ctypes.data_as(_U32),
            batch, channels, outputs, length, counter,
        )
        if rc:
            raise RuntimeError(f'Packed CADE C++ operator returned status {rc}')
        return tuple(int(v) for v in counter)


class CADEStream:
    """One stateful stream batch; filtering stopped packets reclaims their work."""
    def __init__(self, model, native: PackedCADE, batch_size: int):
        if model.training:
            raise ValueError('Set model.eval() before streaming inference')
        if any(param.device.type != 'cpu' for param in model.parameters()):
            raise ValueError('This C++ implementation uses CPU tensors')
        if model.length % 16:
            raise ValueError('Model packet length must be divisible by 16')
        if batch_size < 1:
            raise ValueError('Batch size must be positive')
        self.model = model
        self.native = native
        self.batch_size = batch_size
        self.states = [None] * 5
        self.first_cache = torch.zeros(batch_size, 16, model.length)
        self.deep_cache = []
        self.previous_pool = []
        self.weights = []
        self.half_weights = []
        for depth, layer in enumerate((model.conv2, model.conv3, model.conv4), 1):
            inp = layer.in_channels
            out = layer.out_channels
            length = model.length // (2 ** depth)
            packed_words = (2 * inp + 31) // 32
            self.previous_pool.append(np.zeros((batch_size, length, packed_words), dtype=np.uint32))
            self.deep_cache.append(np.zeros((batch_size, out, length), dtype=np.float32))
            w = np.ascontiguousarray(layer.weight.detach().numpy(), dtype=np.float32)
            self.weights.append(w)
            self.half_weights.append(np.ascontiguousarray(w * 0.5))

    def _first_layer_update(self, new_samples: torch.Tensor, first_sample: int):
        """Apply only the contributions of the newly acquired RF block."""
        if new_samples.ndim != 3 or new_samples.shape[1] != 2:
            raise ValueError('New RF input must have shape [active_packets, 2, block_length]')
        start = int(first_sample)
        end = start + new_samples.shape[-1]
        length = self.model.length
        if start < 0 or end > length:
            raise ValueError('New RF block outside the packet length')
        weights = self.model.conv1.weight.detach()
        for kernel_index in range(3):
            output_start = max(0, start + 1 - kernel_index)
            output_end = min(length, end + 1 - kernel_index)
            if output_start >= output_end:
                continue
            input_start = output_start + kernel_index - 1 - start
            input_end = output_end + kernel_index - 1 - start
            self.first_cache[:, :, output_start:output_end] += torch.einsum(
                'bcl,oc->bol',
                new_samples[:, :, input_start:input_end], weights[:, :, kernel_index],
            )

    def next_block(self, new_samples: torch.Tensor, first_sample: int) -> torch.Tensor:
        """Return the current class scores without observing future blocks."""
        with torch.no_grad():
            self._first_layer_update(new_samples, first_sample)
            net = self.model
            next_states = []
            spike, membrane, _, _, _ = net.lifs[0](net.norm1(self.first_cache), self.states[0])
            next_states.append(membrane)
            pooled = net.pool(spike)
            for i, (norm, lif) in enumerate(zip((net.norm2, net.norm3, net.norm4), net.lifs[1:4])):
                self.native.apply(
                    pooled.detach().numpy(), self.weights[i], self.half_weights[i],
                    self.deep_cache[i], self.previous_pool[i],
                )
                preactivation = torch.from_numpy(self.deep_cache[i])
                spike, membrane, _, _, _ = lif(norm(preactivation), self.states[i + 1])
                next_states.append(membrane)
                pooled = net.pool(spike)
            features = pooled.flatten(1)
            current = net.fc1(net.dropout(features))
            spike, membrane, _, _, _ = net.lifs[4](current, self.states[4])
            next_states.append(membrane)
            logits = net.fc2(net.dropout(spike))
            self.states = next_states
            return logits

    def keep_active(self, keep: torch.Tensor):
        """Discard all state belonging to packets that have already exited."""
        if keep.dtype != torch.bool:
            raise TypeError('Expected a boolean mask')
        mask = keep.detach().cpu().numpy()
        self.first_cache = self.first_cache[keep].contiguous()
        self.states = [x[keep].contiguous() for x in self.states]
        self.deep_cache = [np.ascontiguousarray(x[mask]) for x in self.deep_cache]
        self.previous_pool = [np.ascontiguousarray(x[mask]) for x in self.previous_pool]
        self.batch_size = int(keep.sum())


@torch.no_grad()
def progressive_cade_inference(
    model, signals: torch.Tensor, native: PackedCADE, confidence: float, warmup_steps: int | None = None,
) -> dict[str, torch.Tensor]:
    """Stop per packet; only active packets receive subsequent RF blocks."""
    if model.training:
        raise ValueError('Set model.eval() first')
    if signals.device.type != 'cpu' or signals.ndim != 3:
        raise ValueError('CPU signals must be [packets, 2, packet_length]')
    if signals.shape[-1] != model.length:
        raise ValueError('Unexpected packet length')
    if model.length % model.steps:
        raise ValueError('Use equal RF blocks for this reference implementation')
    batch = signals.shape[0]
    if not batch:
        raise ValueError('Cannot run an empty batch')
    warmup = model.warmup if warmup_steps is None else int(warmup_steps)
    stream = CADEStream(model, native, batch)
    active = torch.arange(batch)
    final_scores = torch.zeros((batch, model.num_classes), dtype=signals.dtype)
    exit_steps = torch.full((batch,), model.steps, dtype=torch.long)
    block_length = model.length // model.steps
    for t in range(model.steps):
        start, end = t * block_length, (t + 1) * block_length
        scores = stream.next_block(signals[active, :, start:end], start)
        selected = torch.zeros(len(active), dtype=torch.bool)
        if t + 1 > warmup:
            selected = scores.softmax(-1).amax(-1) >= float(confidence)
        if t + 1 == model.steps:
            selected.fill_(True)
        final_scores[active[selected]] = scores[selected]
        exit_steps[active[selected]] = t + 1
        if selected.all():
            break
        stream.keep_active(~selected)
        active = active[~selected]
    return {'logits': final_scores, 'exit_steps': exit_steps}
