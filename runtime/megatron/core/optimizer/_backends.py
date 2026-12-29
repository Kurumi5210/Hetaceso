"""Optimizer and multi-tensor operations used by the FlexPipe runtime."""

import torch

try:
    from apex.optimizers import FusedAdam as Adam, FusedSGD as SGD
except ImportError:
    try:
        from transformer_engine.pytorch.optimizers import FusedAdam as Adam, FusedSGD as SGD
    except ImportError:
        # FusedAdam defaults to decoupled weight decay.
        from torch.optim import AdamW as Adam, SGD

try:
    from amp_C import multi_tensor_l2norm, multi_tensor_scale
    from apex.multi_tensor_apply import multi_tensor_applier
except ImportError:
    try:
        from transformer_engine.pytorch.optimizers import (
            multi_tensor_applier, multi_tensor_l2norm, multi_tensor_scale,
        )
    except ImportError:
        multi_tensor_applier = None


def l2_norm(tensors, device):
    """FP32 norm of the concatenated tensors on one rank, including empty ranks."""
    if not tensors:
        return torch.zeros(1, dtype=torch.float32, device=device)
    if multi_tensor_applier is not None and tensors[0].is_cuda:
        overflow = torch.zeros(1, dtype=torch.int32, device=tensors[0].device)
        norm, _ = multi_tensor_applier(multi_tensor_l2norm, overflow, [tensors], False)
        return norm
    norms = torch._foreach_norm(tensors, 2, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).reshape(1)


def scale_tensors(src, dst, factor, overflow=None):
    if not src:
        return
    if multi_tensor_applier is not None and src[0].is_cuda:
        if overflow is None:
            overflow = torch.zeros(1, dtype=torch.int32, device=src[0].device)
        multi_tensor_applier(multi_tensor_scale, overflow, [src, dst], factor)
    else:
        if src is not dst:
            torch._foreach_copy_(dst, src)
        if factor != 1.0:
            torch._foreach_mul_(dst, factor)


def fused_adam_state(state_dict):
    """Represent equal per-parameter torch AdamW steps as a fused Adam group step."""
    states = dict(state_dict['state'])
    groups = []
    for saved_group in state_dict['param_groups']:
        group = dict(saved_group)
        param_states = [states[i] for i in group['params'] if i in states]
        steps = {int(s['step']) for s in param_states if 'step' in s}
        if steps:
            if len(steps) != 1 or any('step' not in s for s in param_states):
                raise ValueError("Fused Adam checkpoints require one step per parameter group")
            group['step'] = steps.pop()
            if group['step'] and len(param_states) != len(group['params']):
                raise ValueError("Cannot merge initialized and unstepped parameters into one fused Adam step")
            for i in group['params']:
                if i in states:
                    states[i] = {k: v for k, v in states[i].items() if k != 'step'}
        groups.append(group)
    return dict(state_dict, state=states, param_groups=groups)


def load_optimizer_state(optimizer, state_dict):
    """Translate the Adam step counter if the checkpoint used another backend."""
    if isinstance(optimizer, torch.optim.AdamW):
        states = dict(state_dict['state'])
        for group in state_dict['param_groups']:
            for i in group['params']:
                if i in states and states[i] and 'step' not in states[i]:
                    states[i] = dict(states[i], step=torch.tensor(float(group.get('step', 0))))
        state_dict = dict(state_dict, state=states)
    elif isinstance(optimizer, Adam) and any('step' in s for s in state_dict['state'].values()):
        state_dict = fused_adam_state(state_dict)
        for group in state_dict['param_groups']:
            for key, value in optimizer.defaults.items():
                group.setdefault(key, value)
    optimizer.load_state_dict(state_dict)
