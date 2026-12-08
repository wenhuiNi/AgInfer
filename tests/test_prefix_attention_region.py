from __future__ import annotations

import dataclasses
import unittest

from aginfer.errors import ValidationError
from aginfer.ir import DType, Device, Function, Op, Program, Region, TensorType, Value
from aginfer.lowering import (
    OperandAccess,
    build_execution_schedule,
    build_lowering_inventory,
    build_memory_plan,
)
from aginfer.providers import (
    PrefixAttentionProblem,
    dump_attention_partial_lowering,
    lower_prefix_attention_commands,
)
from aginfer.providers.build_binding import BuildBinding
from aginfer.providers.rounded_attention import RoundedAttentionPayload
from aginfer.schema import CudaArch



def _program() -> Program:
    pad = TensorType(DType.BOOL, (1, 968), device=Device.CUDA)
    mask_2d = TensorType(DType.BOOL, (1, 968, 968), device=Device.CUDA)
    mask_4d = TensorType(DType.BOOL, (1, 8, 968, 968), device=Device.CUDA)
    query = TensorType(DType.BF16, (1, 8, 968, 256), device=Device.CUDA)
    key_value = TensorType(DType.BF16, (1, 1, 968, 256), device=Device.CUDA)
    output_bshd = TensorType(DType.BF16, (1, 968, 8, 256), device=Device.CUDA)
    output_flat = TensorType(DType.BF16, (1, 968, 2048), device=Device.CUDA)
    return Program(
        functions=(
            Function(
                "main",
                (
                    Value("query", query),
                    Value("key", key_value),
                    Value("value", key_value),
                    Value("pad", pad),
                ),
                ("output",),
                Region(
                    (
                        Op(
                            "broadcast_in_dim",
                            ("pad",),
                            (Value("key_mask", mask_2d),),
                            (
                                ("broadcast_dimensions", (0, 2)),
                                ("shape", (1, 968, 968)),
                            ),
                        ),
                        Op(
                            "broadcast_in_dim",
                            ("pad",),
                            (Value("query_mask", mask_2d),),
                            (
                                ("broadcast_dimensions", (0, 1)),
                                ("shape", (1, 968, 968)),
                            ),
                        ),
                        Op(
                            "logical_and",
                            ("key_mask", "query_mask"),
                            (Value("mask_2d", mask_2d),),
                        ),
                        Op(
                            "broadcast_in_dim",
                            ("mask_2d",),
                            (Value("mask", mask_4d),),
                            (
                                ("broadcast_dimensions", (0, 2, 3)),
                                ("shape", (1, 8, 968, 968)),
                            ),
                        ),
                        Op(
                            "scaled_dot_product_attention",
                            ("query", "key", "value", "mask"),
                            (Value("attention", query),),
                            (
                                ("kv_group_size", 8),
                                ("mask_fill", "dtype_min"),
                                ("scale", 0.0625),
                            ),
                        ),
                        Op(
                            "transpose",
                            ("attention",),
                            (Value("bshd", output_bshd),),
                            (("permutation", (0, 2, 1, 3)),),
                        ),
                        Op(
                            "reshape",
                            ("bshd",),
                            (Value("output", output_flat),),
                            (("shape", (1, 968, 2048)),),
                        ),
                    )
                ),
            ),
        ),
        entry="main",
    )


def _binding() -> BuildBinding:
    payload = RoundedAttentionPayload(CudaArch.SM89, 2, 64_000, "7" * 64)
    return BuildBinding((PrefixAttentionProblem(CudaArch.SM89),), (payload,), 5)


class PrefixAttentionRegionTests(unittest.TestCase):
    def test_problem_accepts_only_exact_prefix_attention(self) -> None:
        inventory = build_lowering_inventory(_program())
        item = next(
            op for op in inventory.ops if op.opcode == "scaled_dot_product_attention"
        )
        problem = PrefixAttentionProblem.from_inventory(
            item, target_arch=CudaArch.SM89
        )
        self.assertEqual(problem, PrefixAttentionProblem(CudaArch.SM89))
        with self.assertRaisesRegex(ValidationError, "prefix envelope"):
            PrefixAttentionProblem.from_inventory(
                dataclasses.replace(item, attributes=item.attributes[:-1]),
                target_arch=CudaArch.SM89,
            )

    def test_region_lowering_fuses_four_mask_ops_attention_and_transpose(self) -> None:
        program = _program()
        inventory = build_lowering_inventory(program)
        schedule = build_execution_schedule(program)
        memory_plan = build_memory_plan(schedule)
        binding = _binding()
        lowering = lower_prefix_attention_commands(
            schedule, inventory, memory_plan, binding, target_arch=CudaArch.SM89
        )
        self.assertTrue(lowering.complete)
        self.assertEqual(len(lowering.capabilities), 1)
        self.assertEqual(len(lowering.commands), 1)
        self.assertEqual(lowering.fused_execution_indices, (0, 1, 2, 3, 4, 5))
        self.assertEqual(lowering.elided_execution_indices, (6,))
        command = lowering.commands[0].command
        self.assertEqual(command.provider_id, 5)
        self.assertEqual(command.payload, binding.payload().to_bytes())
        self.assertEqual(
            tuple(item.access for item in command.operands),
            (
                OperandAccess.READ,
                OperandAccess.READ,
                OperandAccess.READ,
                OperandAccess.READ,
                OperandAccess.WRITE,
            ),
        )
        self.assertEqual(
            schedule.values[command.operands[3].value_id].debug_name,
            "entry_input:pad",
        )
        self.assertEqual(
            schedule.values[command.operands[4].value_id].type.shape,
            (1, 968, 8, 256),
        )
        again = lower_prefix_attention_commands(
            schedule, inventory, memory_plan, binding, target_arch=CudaArch.SM89
        )
        self.assertEqual(
            dump_attention_partial_lowering(lowering),
            dump_attention_partial_lowering(again),
        )


if __name__ == "__main__":
    unittest.main()
