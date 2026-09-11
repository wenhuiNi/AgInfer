"""Two real FP8 provider commands in a tiny AIM. No model/calibration claims."""
import hashlib
from pathlib import Path
import sys
import struct
import tempfile
from dataclasses import replace
from aginfer.aim import AimWriter, Compatibility, VariantPayload, FileVariantPayload
from aginfer.executable import compile_executable_plan
from aginfer.ir import DType, Device, Function, Op, Program, Region, TensorType, Value, attributes
from aginfer.lowering import (CommandOperand, CommandStream, CommandTag, OperandAccess,
    ProviderCommand, build_execution_schedule, build_memory_plan, dump_memory_plan)
from aginfer.providers.fp8 import Fp8Payload
from aginfer.providers.fp8 import lower_fp8
from aginfer.lowering import assemble_command_stream, build_lowering_inventory
from aginfer.constant_store import ConstantStore
from aginfer.source_manifest import build_source_manifest
from aginfer.packed_weights import pack_command_weights
from tests.helpers import write_safetensors
from aginfer.schema import CudaArch, Platform


def program(m=2, n=128, k=128):
    def t(dtype, shape): return TensorType(dtype, shape, device=Device.CUDA)
    x, w, sw = (Value('x', t(DType.BF16, (m,k))),
                Value('w', t(DType.F8_E4M3, (n,k))), Value('sw', t(DType.F32,(n//128,k//128))))
    q, sa, out = (Value('q',t(DType.F8_E4M3,(m,k))),
                  Value('sa',t(DType.F32,(m,k//128))),Value('out',t(DType.BF16,(m,n))))
    return Program((Function('main',(x,w,sw),('out',),Region((
        Op('fp8_block_quantize',('x',),(q,sa),attributes(producer='bf16')),
        Op('fp8_block_gemm',('q','w','sa','sw'),(out,)),))),),'main')


def write_fixture(module_path, path, bad=False):
    module=Path(module_path).read_bytes()
    schedule=build_execution_schedule(program())
    memory=build_memory_plan(schedule)
    commands=[]
    for i,op in enumerate(schedule.ops):
        payload=Fp8Payload(2 if i==0 else 1,2,0 if i==0 else 128,128).to_bytes()
        if bad and i==1: payload=payload[:-1]+b'\x01'
        commands.append(ProviderCommand(CommandTag.CUDA_KERNEL,6,1,0,
            hashlib.sha256(payload).hexdigest(),
            tuple(CommandOperand(v,OperandAccess.READ) for v in op.inputs)+
            tuple(CommandOperand(v,OperandAccess.WRITE) for v in op.outputs),payload,capture_safe=True))
    stream=CommandStream(target_arch=CudaArch.SM120,
        memory_plan_sha256=hashlib.sha256(dump_memory_plan(memory).encode()).hexdigest(),
        value_count=len(schedule.values),arena_bytes=memory.arena_bytes,state_bytes=memory.state_bytes,
        workspace_bytes=0,commands=tuple(commands))
    plan=compile_executable_plan(schedule,memory,stream,(),weights_bytes=256)
    AimWriter.write(Path(path),platform=Platform.LINUX_X86_64_GNU,
        manifest={'kind':'synthetic-fp8-command-contract'},graph={},tensors={},
        compatibility=Compatibility(cuda_driver_min=12080),
        variants=(VariantPayload(CudaArch.SM120,module,bytes(256),plan.data),))


def write_resident_fixture(module_path, path):
    """Use unmodified generic ConstantStore + streaming weight packer."""
    p=program();f=p.functions[0];x,w,sw=f.inputs
    constants=(Op('constant_ref',(),(w,),attributes(namespace='model',name='w')),
               Op('constant_ref',(),(sw,),attributes(namespace='model',name='sw')))
    p=replace(p,functions=(replace(f,inputs=(x,),body=Region(constants+f.body.ops)),))
    schedule=build_execution_schedule(p);memory=build_memory_plan(schedule)
    inventory=build_lowering_inventory(p)
    lowered=lower_fp8(schedule,target_arch=CudaArch.SM120)
    stream=assemble_command_stream(schedule,memory,lowered.commands,target_arch=CudaArch.SM120)
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory)
        write_safetensors(root/'model.safetensors',{
            'w':('F8_E4M3',[128,128],b'\x38'*(128*128)),
            'sw':('F32',[1,1],struct.pack('<f',1.0)),})
        store=ConstantStore(build_source_manifest(root))
        packed=pack_command_weights(root/'packed.bin',schedule,memory,inventory,stream,constants=store)
        plan=compile_executable_plan(schedule,memory,stream,packed.spans,weights_bytes=packed.byte_size)
        plan_path=root/'plan.bin'
        plan_path.write_bytes(plan.data)
        AimWriter.write_streaming(Path(path),platform=Platform.LINUX_X86_64_GNU,
            manifest={'kind':'synthetic-resident-fp8-command-contract'},graph={},tensors={},
            compatibility=Compatibility(cuda_driver_min=12080),
            variants=(FileVariantPayload(CudaArch.SM120,Path(module_path),packed.path,plan_path),))


if __name__=='__main__':
    write_fixture(sys.argv[1],sys.argv[2])
    write_fixture(sys.argv[1],sys.argv[3],True)
    if len(sys.argv)==5: write_resident_fixture(sys.argv[1],sys.argv[4])
