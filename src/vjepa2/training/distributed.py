"""One process per device under torchrun, with an unpadded validation partition."""

from contextlib import contextmanager
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


@contextmanager
def training_device(name):
    device = torch.device(name)
    launched = "LOCAL_RANK" in os.environ and int(os.environ.get("WORLD_SIZE", 1)) > 1
    if not launched:
        yield device
        return
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        yield device
    finally:
        dist.destroy_process_group()


def training_model(model, device):
    if world_size() == 1:
        return model
    # Some mask tokens and the AC checkpoint's camera-extrinsics head can be unused.
    device_ids = [device.index] if device.type == "cuda" else None
    return DistributedDataParallel(model, device_ids=device_ids, find_unused_parameters=True,
                                   broadcast_buffers=False, gradient_as_bucket_view=True)


def sample_partition(dataset, training, seed, epoch):
    if world_size() == 1:
        return None
    if training:
        sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
        sampler.set_epoch(epoch)
        return sampler
    return range(rank(), len(dataset), world_size())


def mean_metrics(totals, count, device):
    values = torch.tensor([count, *totals.values()], device=device, dtype=torch.float64)
    if world_size() > 1:
        dist.all_reduce(values)
    count, *sums = values.tolist()
    return {**{key: value / count for key, value in zip(totals, sums)}, "samples": int(count)}


def collect_rng(state):
    if world_size() == 1:
        return [state]
    all_states = [None] * world_size() if rank() == 0 else None
    dist.gather_object(state, all_states, dst=0)
    return all_states


def barrier():
    if world_size() > 1:
        dist.barrier()
