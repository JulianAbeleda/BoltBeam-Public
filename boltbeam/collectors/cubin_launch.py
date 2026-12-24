#!/usr/bin/env python3
"""Replay a compiler-exported cubin through the CUDA driver API, so Nsight Compute can see it.

A compiler that drives the GPU without the CUDA driver (tinygrad's NV backend submits its own queues) is invisible
to ncu.  Its producer contract is a cubin plus the launch spec -- ``tinygrad.nv_cubin_capture.v1``: per captured
kernel ``name``, ``cubin_path``, ``cubin_sha256``, ``shared_mem`` (the launch-sized shared memory; older
captures carry only ``shmem_usage``) and ``calls`` (``global_size`` = grid in blocks,
``local_size`` = block, ``vals`` = 32-bit scalar parameters after the buffer pointers, ``n_bufs`` and ``buf_meta``
sizes).  This module loads that cubin with ``cuModuleLoadData`` and launches it with ``cuLaunchKernel`` in an ordinary
context -- through ``libcuda`` directly, no compiler import -- so ``boltbeam ncu-collect`` can profile it.  The
explicit flags (``--cubin --symbol --grid --block ...``) keep the older launcher's interface.

  python3 -m boltbeam.collectors.cubin_launch --capture cap.json --kernel E_2_137_... --label ssm_in:128 --out launch.json

With ``--label ROLE:M`` exactly one launch is bracketed by cuProfilerStart/Stop and ``SHAPE ROLE M 1`` is printed
(the collector's labelling protocol; ncu runs with --profile-from-start off).
``--condition-mib N`` streams N MiB (``cuMemsetD8``) between a reheat and each timed launch to evict L2.
"""
from __future__ import annotations

import argparse, hashlib, json, pathlib
from typing import Any, Mapping
from boltbeam.core.refused import owner_import   # owner tooling (exp only), refused by name where absent

CAPTURE_SCHEMA = "tinygrad.nv_cubin_capture.v1"
SCHEMA = "boltbeam.cubin_launch.v1"


def launch_spec_from_capture(capture:Mapping[str, Any], kernel:str, call:int=0) -> dict[str, Any]:
  """One launch spec from the producer contract; refuses anything malformed or not matching its sha256."""
  if capture.get("schema") != CAPTURE_SCHEMA: raise ValueError(f"not a {CAPTURE_SCHEMA} document")
  rows = [r for r in capture.get("captured", ()) if r.get("name") == kernel or r.get("name", "").startswith(kernel)]
  if len(rows) != 1: raise ValueError(f"{len(rows)} captured kernels match {kernel!r}")
  row = rows[0]
  calls = row.get("calls") or []
  if not 0 <= call < len(calls): raise ValueError(f"kernel {row['name']} has {len(calls)} captured calls")
  c = calls[call]
  sizes = [int(b["size"]) for b in c.get("buf_meta", ())]
  if len(sizes) != int(c["n_bufs"]) or any(s <= 0 for s in sizes): raise ValueError("buf_meta sizes do not cover n_bufs")
  grid, block = [int(x) for x in c["global_size"]], [int(x) for x in c["local_size"]]
  if len(grid) != 3 or len(block) != 3: raise ValueError("grid and block must be 3-dimensional")
  return {"cubin_path": row["cubin_path"], "cubin_sha256": row["cubin_sha256"], "symbol": row["name"], "grid": grid,
          "block": block, "shared_mem": int(row["shared_mem"] if "shared_mem" in row else row.get("shmem_usage") or 0), "buf_sizes": sizes,
          "vals": [int(v) for v in c.get("vals", ())], "val_groups": [1] * len(c.get("vals", ()))}


def launch(spec:Mapping[str, Any], *, reps:int=3, warmup:int=20, condition_mib:int=0, profile_one:bool=False,
           libcuda:str="libcuda.so.1", bridge=None) -> dict[str, Any]:
  """Warm up, time ``reps`` launches with events (runtime/cuda_device.py, the one loop in collectors/kernel_timer.py);
  with ``profile_one`` also bracket exactly one launch in cuProfilerStart/Stop (the collector runs ncu with
  --profile-from-start off). ``condition_mib`` rewrites that many MiB before each timed launch to evict L2."""
  from boltbeam.collectors.kernel_timer import samples
  from boltbeam.runtime.cuda_device import Cuda, _Driver
  blob = pathlib.Path(spec["cubin_path"]).read_bytes()
  sha = hashlib.sha256(blob).hexdigest()
  if spec.get("cubin_sha256") and spec["cubin_sha256"] != sha: raise ValueError("cubin bytes do not match the captured sha256")
  vals, groups = spec["vals"], spec.get("val_groups") or [1] * len(spec["vals"])
  if sum(groups) != len(vals): raise ValueError("val_groups do not cover vals")
  cuda = bridge or Cuda(0, driver=_Driver(libcuda))
  try:
    fn = cuda.pipeline(cuda.module(blob), spec["symbol"])["pso"]
    bufs = [cuda.buffer(length=size) for size in spec["buf_sizes"]]
    holders, cursor = [], 0
    for width in groups:
      holders.append(("value", b"".join(int(v).to_bytes(4, "little", signed=True) for v in vals[cursor:cursor + width]))); cursor += width
    bound = [*bufs, *[h[1] for h in holders]]
    grid, block = tuple(spec["grid"]), tuple(spec["block"])
    once = lambda: cuda.dispatch(fn, bound, grid, block, spec["shared_mem"])  # noqa: E731
    flush = cuda.buffer(length=condition_mib << 20) if condition_mib else None
    before = (lambda: cuda.driver.memset(flush, 1, condition_mib << 20)) if flush else None
    if profile_one:
      samples(once, warmups=warmup, count=0)  # warm first, then exactly one profiled launch
      cuda.profiler(True); once(); cuda.profiler(False)
      warmup = 0
    us = samples(once, warmups=warmup, count=reps, before=before)
  finally:
    if bridge is None: cuda.close()
  return {"schema": SCHEMA, **{k: spec[k] for k in ("symbol", "grid", "block", "shared_mem", "buf_sizes", "vals", "val_groups")},
          "cubin": str(spec["cubin_path"]), "cubin_sha256": sha, "reps": reps, "warmup": warmup, "condition_mib": condition_mib,
          "event_us_per_launch": sum(us) / len(us), "verdict": "CUDA_LAUNCH_OK"}


def _ints(text:str | None) -> list[int]: return [int(x) for x in text.split(",")] if text else []


def spec_from_args(args:argparse.Namespace) -> dict[str, Any]:
  if args.capture:
    return launch_spec_from_capture(json.loads(pathlib.Path(args.capture).read_text()), args.kernel, args.call)
  if not (args.cubin and args.symbol): raise SystemExit("either --capture/--kernel or --cubin/--symbol")
  grid = _ints(args.grid) or [args.grid_x, 1, 1]
  block = _ints(args.block) or [args.block_x, 1, 1]
  sizes = _ints(args.buf_sizes) or [args.buf_bytes] * args.n_bufs
  if len(sizes) != args.n_bufs: raise SystemExit(f"--buf-sizes has {len(sizes)} entries but --n-bufs is {args.n_bufs}")
  vals = _ints(args.vals)
  return {"cubin_path": str(args.cubin), "cubin_sha256": None, "symbol": args.symbol, "grid": grid, "block": block,
          "shared_mem": args.shared_mem, "buf_sizes": sizes, "vals": vals, "val_groups": _ints(args.val_groups) or [1] * len(vals)}


def main(argv:list[str] | None=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--capture", help=f"{CAPTURE_SCHEMA} JSON"); ap.add_argument("--kernel"); ap.add_argument("--call", type=int, default=0)
  ap.add_argument("--cubin"); ap.add_argument("--symbol")
  ap.add_argument("--grid-x", type=int, default=12288); ap.add_argument("--block-x", type=int, default=32)
  ap.add_argument("--grid"); ap.add_argument("--block")
  ap.add_argument("--shared-mem", type=int, default=0)
  ap.add_argument("--n-bufs", type=int, default=4); ap.add_argument("--buf-bytes", type=int, default=64 << 20)
  ap.add_argument("--buf-sizes"); ap.add_argument("--vals"); ap.add_argument("--val-groups")
  ap.add_argument("--reps", type=int, default=3); ap.add_argument("--warmup", type=int, default=20)
  ap.add_argument("--condition-mib", type=int, default=0)
  ap.add_argument("--label", help="ROLE:M -- print 'SHAPE ROLE M <launches>' for the ncu collector")
  ap.add_argument("--out", type=pathlib.Path)
  ap.add_argument("--routed-a16", nargs=3,metavar=("GATE","HEAD","DOWN"),help="screen generated float-input expert pair against captured and FP64 results")
  ap.add_argument("--product-a16",nargs=2,metavar=("MANIFEST","CAPTURE"),help="screen a single Q8 product on a captured engine node against FP64")
  args = ap.parse_args(argv)
  result = product_screen(args) if args.product_a16 else routed_screen(args) if args.routed_a16 else launch(spec_from_args(args), reps=args.reps, warmup=args.warmup, condition_mib=args.condition_mib,
                  profile_one=bool(args.label))
  if args.label:
    role, m = args.label.split(":")
    print(f"SHAPE {role} {m} 1", flush=True)
  text = json.dumps(result, indent=2, sort_keys=True)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(text + "\n")
  print(text)
  return 2 if result.get("refused") else 0


def _captured(path, desc):
  f=path.parent/desc["file"]
  if f.resolve().parent!=path.resolve().parent or f.stat().st_size!=desc["bytes"]:
    raise ValueError(f"capture path or byte count mismatch: {f}")
  return f.read_bytes()


def _screen_error(actual, stock, ref):
  import numpy as np
  if not all(np.isfinite(x).all() for x in (actual,stock,ref)): raise ValueError("nonfinite routed result")
  def rms(x): return float(np.sqrt(np.mean(np.square(x-ref))))
  return dict(generated_rmse=rms(actual),stock_rmse=rms(stock),different=int(np.count_nonzero(actual.view("u4")!=stock.view("u4"))),
              values=int(actual.size),max_abs=float(np.max(np.abs(actual-ref))))


def _condition(cuda,buf,n):
  # The default-stream memset must finish before replay on the nonblocking graph stream.
  cuda.driver.memset(buf,1,n)
  cuda.driver.call("cuCtxSynchronize")


def _screen_samples(cuda,graph,args,result):
  if not args.reps: return result
  import statistics
  from boltbeam.collectors.kernel_timer import samples
  n=args.condition_mib<<20
  tmp=cuda.buffer(length=n) if n else None
  before=(lambda:_condition(cuda,tmp,n)) if tmp else None
  times=samples(lambda:cuda.replay(graph),warmups=args.warmup,count=args.reps,before=before)
  return dict(result,median_us=statistics.median(times),samples_us=times,condition_mib=args.condition_mib)


def routed_screen(args):
  import numpy as np
  a = owner_import("boltbeam.search.generator_repo").module("region_a16")   # the generator's routed plan (owner tooling)
  from boltbeam.runtime.cuda_device import Cuda, build_cubin, find_nvcc
  if args.label or args.capture or args.cubin or args.reps<=0 or args.warmup<0 or args.condition_mib<0: raise ValueError("invalid routed screen options")
  paths=list(map(pathlib.Path,args.routed_a16))
  rp=a.routed_plan(*paths)
  records=[json.loads(p.read_text()) for p in paths]
  def read(i,k): return _captured(paths[i],records[i]["out"] if k=="out" else records[i]["src"][k])
  gate,up,down=read(0,0),read(0,5),read(2,0)
  scales=[read(0,3),read(0,8),read(2,3)]
  x,ids=read(1,0),read(2,2)
  route=np.frombuffer(ids,"<i4")
  if min(route)<0 or max(route)>=rp.experts: raise ValueError("invalid routed expert ID")
  count=rp.width*rp.slots
  stock=[np.frombuffer(read(2,k),"<f4").reshape(count,-1) for k in (1,"out")]
  inp=np.frombuffer(x,"<f4").reshape(rp.width,-1)
  refs=[np.empty(v.shape,dtype="f8") for v in stock]
  banks=[np.frombuffer(b,"u1").reshape(rp.experts,-1) for b in (gate,up,down)]
  for expert in np.unique(route):
    loc=np.where(route==expert)[0]
    def product(p,i,values):
      return (values @ a.decode_weights(p,banks[i][expert]).T)*np.frombuffer(scales[i],"<f4")[expert]
    g,u=(product(rp.gate,i,inp[loc//rp.slots]) for i in (0,1))
    refs[0][loc]=g/(1+np.exp(-g))*u
    refs[1][loc]=product(rp.down,2,refs[0][loc])
  blob=build_cubin(find_nvcc(),a.routed_source(rp))
  cuda=Cuda()
  try:
    mod=cuda.module(blob)
    y,z=[cuda.buffer(length=v.nbytes) for v in stock]
    wb,ub,db,xb,ib,gs,us,ds=map(cuda.buffer,[gate,up,down,x,ids,*scales])
    def call(name,p,ptrs):
      return ("kernel",cuda.pipeline(mod,name)["pso"],ptrs,[p.grid[0],count,1],[p.threads,1,1],0,False)
    graph=cuda.graph([call("a16_gate",rp.gate,[y,wb,xb,ib,gs,ub,us]),call("a16_down",rp.down,[z,db,y,ib,ds])])
    cuda.replay(graph)
    errors={name:_screen_error(np.frombuffer(cuda.read(ptr,v.nbytes),"<f4").reshape(v.shape),v,ref)
            for name,ptr,v,ref in zip(("gate_up","down"),(y,z),stock,refs)}
    result=dict(width=rp.width,slots=rp.slots,unique=int(len(np.unique(route))),errors=errors,
                inputs=args.routed_a16,cubin_sha256=hashlib.sha256(blob).hexdigest(),scope="captured chain only, no reply proof")
    if any(t["generated_rmse"]>t["stock_rmse"] for t in errors.values()):
      return dict(result,refused="generated RMSE exceeds stock against FP64")
    return _screen_samples(cuda,graph,args,result)
  finally: cuda.close()


def _product_launch(m,cap):
  from boltbeam import formats
  names=formats.field("ggml_type_name")
  src_types=[names["Q8_0"],"f32"]
  block=formats.field("block")
  CAPTURE_SCHEMA = owner_import("boltbeam.search.node_check", "CAPTURE_SCHEMA")
  if (cap.get("schema")!=CAPTURE_SCHEMA or cap["build"] not in m["engine"]["builds"] or cap["op"]!="MUL_MAT" or
      cap["inputs_read"]!="before the node ran" or cap["fused"] or [s["type"] for s in cap["src"]]!=src_types):
    raise ValueError("require a build-matched unfused Q8 product")
  w,x=cap["src"]
  k,n=w["ne"][:2]
  t=x["ne"][1]
  for desc,d0,d1,fmt in ((w,k,n,"Q8_0"),(x,k,t,"F32"),(cap["out"],n,t,"F32")):
    count,size=block[fmt]
    pitch=d0//count*size
    if (d0%count or min(d0,d1)<=0 or desc["ne"]!=[d0,d1,1,1] or desc["bytes"]!=d1*pitch
        or desc["nb"]!=[size,pitch,d1*pitch,d1*pitch]): raise ValueError("expected contiguous product inputs and output")
  matches=[]
  for e in m["entries"]:
    ops=e["match"]["ops"]
    if (e["evidence"]["family"]=="region_a16.v1" and len(ops)==1 and ops[0]["op"]=="GGML_OP_MUL_MAT" and
        ops[0]["src_types"]==src_types and ops[0]["src_ne"]==[w["ne"],x["ne"]] and
        ops[0]["ne"]==cap["out"]["ne"] and ops[0]["type"]==cap["out"]["type"]=="f32" and
        len(e["launches"])==1 and e["launches"][0]["args"]==[dict(node=0,src=i) for i in (-1,0,1)]): matches.append(e)
  if len(matches)!=1: raise ValueError(f"need one matching A16 product, found {len(matches)}")
  return matches[0]["launches"][0]


def product_screen(args):
  import numpy as np
  node_check = owner_import("boltbeam.search.node_check")
  fr = owner_import("boltbeam.collectors.fp64_reference")
  from boltbeam.runtime.cuda_device import Cuda
  if args.routed_a16 or args.capture or args.cubin or args.label or min(args.reps,args.warmup,args.condition_mib)<0:
    raise ValueError("invalid product screen options")
  manifest,path=map(pathlib.Path,args.product_a16)
  m,cap=(json.loads(f.read_text()) for f in (manifest,path))
  call=_product_launch(m,cap)
  kernel,launch=call["kernel"],call["launch"]
  file=(manifest.parent/kernel["file"]).resolve()
  if not file.is_relative_to(manifest.parent.resolve()): raise ValueError("cubin outside manifest")
  blob=file.read_bytes()
  if hashlib.sha256(blob).hexdigest()!=kernel["sha256"]: raise ValueError("product cubin SHA mismatch")
  w,x,stock=(_captured(path,d) for d in (*cap["src"],cap["out"]))
  r=node_check.reference(cap,path.parent,m["engine"]["name"])
  ref,unit=r["ref"],r["unit"]
  def array(data): return np.frombuffer(data,"<f4").reshape(ref.shape)
  cuda=Cuda()
  try:
    y=cuda.buffer(length=len(stock))
    pso=cuda.pipeline(cuda.module(blob),kernel["symbol"])["pso"]
    graph=cuda.graph([("kernel",pso,[y,cuda.buffer(w),cuda.buffer(x)],launch["grid"],launch["block"],launch["shared_bytes"],False)])
    cuda.replay(graph)
    actual=array(cuda.read(y,len(stock)))
    score=fr.verdict(fr.errors(array(stock),ref,unit),fr.errors(actual,ref,unit),unit)
    result=dict(kernel=kernel,inputs=args.product_a16,width=cap["out"]["ne"][1],weight=cap["src"][0]["name"],
                errors=_screen_error(actual,array(stock),ref),gate=score,scope="captured Q8 product only, no reply proof")
    if score["verdict"]=="fail": return dict(result,refused="generated product fails FP64 gate")
    return _screen_samples(cuda,graph,args,result)
  finally: cuda.close()


if __name__ == "__main__":
  raise SystemExit(main())
