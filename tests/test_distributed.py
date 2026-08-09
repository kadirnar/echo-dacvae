"""Network-free tests for torchrun environment and device contracts."""

import unittest
from unittest.mock import Mock, call, patch

import torch

from vyvotts.distributed import DistributedContext, initialize_distributed, shard_indices


class DistributedContextTest(unittest.TestCase):
    def test_single_process_defaults_do_not_claim_ddp(self):
        context = DistributedContext.from_environment({})

        self.assertFalse(context.is_distributed)
        self.assertTrue(context.is_main_process)
        self.assertEqual(context.trainer_local_rank, -1)

    def test_torchrun_ranks_keep_global_and_local_identity_separate(self):
        context = DistributedContext.from_environment(
            {
                "LOCAL_RANK": "2",
                "RANK": "10",
                "WORLD_SIZE": "16",
                "LOCAL_WORLD_SIZE": "8",
            }
        )

        self.assertTrue(context.is_distributed)
        self.assertFalse(context.is_main_process)
        self.assertEqual(context.local_rank, 2)
        self.assertEqual(context.rank, 10)
        self.assertEqual(context.trainer_local_rank, 2)
        self.assertEqual(context.device(), torch.device("cuda:2"))

    def test_distributed_launch_requires_complete_rank_metadata(self):
        with self.assertRaisesRegex(ValueError, "LOCAL_RANK is required"):
            DistributedContext.from_environment({"WORLD_SIZE": "8", "RANK": "0"})
        with self.assertRaisesRegex(ValueError, "smaller than WORLD_SIZE"):
            DistributedContext.from_environment({"WORLD_SIZE": "2", "LOCAL_RANK": "0", "RANK": "2"})

    def test_cuda_device_is_selected_before_process_group_initialization(self):
        context = DistributedContext(local_rank=1, rank=1, world_size=2, local_world_size=2)
        events = Mock()

        with (
            patch("vyvotts.distributed.torch.cuda.is_available", return_value=True),
            patch("vyvotts.distributed.torch.cuda.device_count", return_value=2),
            patch(
                "vyvotts.distributed.torch.cuda.set_device",
                side_effect=lambda rank: events("set_device", rank),
            ),
            patch("vyvotts.distributed.dist.is_initialized", return_value=False),
            patch(
                "vyvotts.distributed.dist.init_process_group",
                side_effect=lambda **kwargs: events("init", kwargs["backend"]),
            ),
            patch("vyvotts.distributed.dist.get_rank", return_value=1),
            patch("vyvotts.distributed.dist.get_world_size", return_value=2),
        ):
            result = initialize_distributed(context)

        self.assertIs(result, context)
        self.assertEqual(
            events.call_args_list,
            [call("set_device", 1), call("init", "nccl")],
        )

    def test_rank_outside_visible_cuda_devices_fails_before_initialization(self):
        context = DistributedContext(local_rank=2, rank=2, world_size=4, local_world_size=4)
        with (
            patch("vyvotts.distributed.torch.cuda.is_available", return_value=True),
            patch("vyvotts.distributed.torch.cuda.device_count", return_value=2),
            patch("vyvotts.distributed.dist.init_process_group") as initialize,
            self.assertRaisesRegex(RuntimeError, "cannot select"),
        ):
            initialize_distributed(context)

        initialize.assert_not_called()

    def test_strided_data_shards_are_disjoint_and_complete(self):
        shards = [set(shard_indices(11, rank=rank, world_size=4)) for rank in range(4)]

        self.assertEqual(set.union(*shards), set(range(11)))
        for rank, shard in enumerate(shards):
            for other_rank, other in enumerate(shards):
                if rank != other_rank:
                    self.assertFalse(shard.intersection(other))

        with self.assertRaisesRegex(ValueError, "0 <= rank"):
            shard_indices(5, rank=2, world_size=2)


if __name__ == "__main__":
    unittest.main()
