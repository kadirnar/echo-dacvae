"""Shared torchrun rank and device setup for training and dataset preparation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


def _environment_integer(
    environment: Mapping[str, str],
    name: str,
    default: int | None = None,
) -> int:
    raw = environment.get(name)
    if raw is None:
        if default is None:
            raise ValueError(f"{name} is required for a distributed launch.")
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer; received {raw!r}.") from exc
    if value < 0:
        raise ValueError(f"{name} must be non-negative; received {value}.")
    return value


@dataclass(frozen=True)
class DistributedContext:
    """Environment-derived identity for one torchrun process."""

    local_rank: int
    rank: int
    world_size: int
    local_world_size: int

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> "DistributedContext":
        """Parse torchrun variables without initializing CUDA or a process group."""
        values = os.environ if environment is None else environment
        world_size = _environment_integer(values, "WORLD_SIZE", 1)
        if world_size == 0:
            raise ValueError("WORLD_SIZE must be positive.")
        distributed = world_size > 1
        local_rank = _environment_integer(
            values,
            "LOCAL_RANK",
            None if distributed else 0,
        )
        rank = _environment_integer(values, "RANK", None if distributed else 0)
        local_world_size = _environment_integer(values, "LOCAL_WORLD_SIZE", world_size)
        if local_world_size == 0:
            raise ValueError("LOCAL_WORLD_SIZE must be positive.")
        if rank >= world_size:
            raise ValueError(f"RANK {rank} must be smaller than WORLD_SIZE {world_size}.")
        if local_rank >= local_world_size:
            raise ValueError(
                f"LOCAL_RANK {local_rank} must be smaller than LOCAL_WORLD_SIZE {local_world_size}."
            )
        return cls(
            local_rank=local_rank,
            rank=rank,
            world_size=world_size,
            local_world_size=local_world_size,
        )

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def trainer_local_rank(self) -> int:
        """Return the rank convention expected by Transformers TrainingArguments."""
        return self.local_rank if self.is_distributed else -1

    def device(self) -> torch.device:
        """Return this process's device without mutating global CUDA state."""
        if self.is_distributed:
            return torch.device(f"cuda:{self.local_rank}")
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def initialize_distributed(
    context: DistributedContext | None = None,
    *,
    timeout_seconds: int = 7200,
) -> DistributedContext:
    """Select the local GPU and initialize NCCL once for a torchrun process."""
    context = context or DistributedContext.from_environment()
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")
    if not context.is_distributed:
        return context
    if not torch.cuda.is_available():
        raise RuntimeError("Multi-GPU training and data preparation require CUDA.")
    device_count = torch.cuda.device_count()
    if context.local_rank >= device_count:
        raise RuntimeError(
            f"LOCAL_RANK {context.local_rank} cannot select one of {device_count} CUDA devices."
        )

    torch.cuda.set_device(context.local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=timeout_seconds),
        )
    actual_rank = dist.get_rank()
    actual_world_size = dist.get_world_size()
    if actual_rank != context.rank or actual_world_size != context.world_size:
        raise RuntimeError(
            "Initialized process-group identity does not match torchrun environment: "
            f"rank/world={actual_rank}/{actual_world_size}, "
            f"environment={context.rank}/{context.world_size}."
        )
    return context


def cleanup_distributed(*, barrier: bool = True) -> None:
    """Synchronize an initialized group when requested, then release it."""
    if not dist.is_initialized():
        return
    if barrier:
        dist.barrier()
    dist.destroy_process_group()


def shard_indices(total_items: int, *, rank: int, world_size: int) -> range:
    """Return a deterministic, disjoint strided shard for one global rank."""
    if total_items < 0:
        raise ValueError("total_items must be non-negative.")
    if world_size <= 0:
        raise ValueError("world_size must be positive.")
    if rank < 0 or rank >= world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size.")
    return range(rank, total_items, world_size)


__all__ = [
    "DistributedContext",
    "cleanup_distributed",
    "initialize_distributed",
    "shard_indices",
]
