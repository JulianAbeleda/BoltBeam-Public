"""Conservative argument origins and byte bounds for a CUDA kernel's straight-line PDL prefix."""
from __future__ import annotations

import re

_BANK = re.compile(r"c\[0x0\]\[(0x[0-9a-f]+)\]")
_ADDRESS = re.compile(r"desc\[(UR\d+)\]\[R(\d+)\.64(?:\+(0x[0-9a-f]+))?\]")
_REGISTER = re.compile(r"R(\d+)(?:\.reuse)?")
_WORD_OPS = {"IMAD", "LDC", "LOP3.LUT", "S2R", "SHF.L.U32", "VIMNMX.U32"}
_UINT32 = (1 << 32) - 1


def parameter_layout(elf: str, symbol: str) -> tuple[int, int, list[dict]]:
  """Read the exact symbol's bank-0 base, extent, and parameter extents from cuobjdump."""
  heading = re.compile(r"^" + re.escape(f".nv.info.{symbol}") + r"\r?$", re.M)
  match = heading.search(elf)
  if match is None or heading.search(elf, match.end()) is not None:
    raise ValueError("compiled wait prefix requires one exact ELF ABI section")
  following = re.compile(r"^\.nv\.", re.M).search(elf, match.end())
  body = elf[match.end():following.start() if following else len(elf)]
  bases = re.findall(r"EIATTR_PARAM_CBANK\s+Format:\s+EIFMT_SVAL\s+Value:\s+0x[0-9a-f]+\s+(0x[0-9a-f]+)", body)
  if len(bases) != 1:
    raise ValueError("compiled wait prefix has no unique parameter bank")
  packed = int(bases[0], 16)
  params = [{"ordinal": int(ordinal, 16), "offset": int(offset, 16), "bytes": int(width, 16)}
            for ordinal, offset, width in re.findall(
              r"Ordinal\s*:\s*(0x[0-9a-f]+)\s+Offset\s*:\s*(0x[0-9a-f]+)\s+Size\s*:\s*(0x[0-9a-f]+)", body)]
  return packed & 0xffff, packed >> 16, params


def parameter_bank(elf: str, symbol: str) -> tuple[int, dict[int, int]]:
  """The straight-line proof admits only standalone aligned 64-bit parameter slots."""
  base, size, params = parameter_layout(elf, symbol)
  pointers = {}
  for param in params:
    offset, width = param["offset"], param["bytes"]
    if width == 8 and offset % 8 == 0 and offset + width <= size:
      if base + offset in pointers:
        raise ValueError("compiled wait prefix has overlapping parameter slots")
      pointers[base + offset] = param["ordinal"]
  if not pointers:
    raise ValueError("compiled wait prefix has no 64-bit parameter slots")
  return base, pointers


def compiled_parameter_elf(library, symbol: str, profile: str) -> tuple[str, str]:
  """Dump only the single exact CUDA ELF member that owns the symbol."""
  import pathlib, subprocess, tempfile
  from boltbeam.core.canonical import sha256_file
  from boltbeam.runtime.cuda_device import elf_symbols, find_cuda_tool

  if not (tool := find_cuda_tool("cuobjdump")):
    raise ValueError("cuobjdump is required for exact ELF parameter metadata")
  with tempfile.TemporaryDirectory() as scratch:
    member = library
    if library.suffix != ".cubin":
      subprocess.run([tool, "--extract-elf", profile, str(library.resolve())], cwd=scratch,
                     capture_output=True, text=True, timeout=90, check=True)
      matches = [path for path in pathlib.Path(scratch).glob(f"*.{profile}.cubin")
                 if symbol in elf_symbols(path.read_bytes(), entry=True)]
      if len(matches) != 1:
        raise ValueError(f"expected one ELF member for exact symbol/profile {symbol}/{profile}, found {len(matches)}")
      member = matches[0]
    dump = subprocess.run([tool, "--dump-elf", "--gpu-architecture", profile, str(member.resolve())],
                          capture_output=True, text=True, timeout=30, check=True)
    return dump.stdout, sha256_file(member)


def parameter_reads(elf: str, symbol: str, sites: list[dict], census: dict) -> dict:
  """Locate direct constant-bank loads in the ELF parameter extents."""
  base, size, params = parameter_layout(elf, symbol)
  ordinals, end = set(), 0
  for param in sorted(params, key=lambda p: p["offset"]):
    start, width = param["offset"], param["bytes"]
    if param["ordinal"] in ordinals or width <= 0 or start < end or start + width > size:
      raise ValueError("ELF parameter extents overlap, repeat an ordinal, or leave the parameter bank")
    ordinals.add(param["ordinal"])
    end = start + width
  if not params:
    raise ValueError("ELF parameter bank has no parameter extents")
  reads, unresolved = [], []
  for load in census["loads"]:
    operand = load["operands"]
    if load["from"] != "constant" or len(operand) != 2 or not (src := _BANK.fullmatch(operand[1])):
      continue
    offset, width = int(src[1], 16) - base, load["width_bytes"]
    if offset >= size or (offset < 0 and (width is None or offset + width <= 0)):
      continue
    owners = [p for p in params if width is not None and p["offset"] <= offset and offset + width <= p["offset"] + p["bytes"]]
    row = {"pc": load["pc"], "bank_offset": offset, "bytes": width}
    if len(owners) != 1:
      unresolved.append({**row, "reason": "direct load span is not contained in one ELF parameter"})
      continue
    param = owners[0]
    reads.append({**row, "ordinal": param["ordinal"], "parameter_offset": offset - param["offset"]})
  return {"scope": "static direct bank-0 loads; no source member type, global-load origin, or safety proof",
          "bank_base": base, "bank_bytes": size,
          "parameters": sorted(params, key=lambda p: p["ordinal"]),
          "wait_pcs": [site["pc"] for site in sites if re.fullmatch(r"(?:@!?P[0-7] )?ACQBULK", site["text"])],
          "parameter_reads": reads, "unresolved_parameter_reads": unresolved}


def load_origins(sites: list[dict], bank: tuple[int, dict[int, int]]) -> dict:
  """Bind load arguments and report byte bounds when the decoder establishes them."""
  bank_base, slots = bank
  pointers: dict[int, tuple[int, int | None]] = {}
  scalar_max: dict[int, int] = {}
  def bound(text: str) -> int | None:
    if text == "RZ":
      return 0
    if reg := _REGISTER.fullmatch(text):
      return scalar_max.get(int(reg[1]))
    if re.fullmatch(r"0x[0-9a-f]+", text) and int(text, 16) <= _UINT32:
      return int(text, 16)
    return None
  descriptors: set[str] = set()
  loads = []
  for index, row in enumerate(sites):
    pc, text = row["pc"], row["text"]
    if pc != 16 * index:
      raise ValueError(f"non-contiguous pre-wait instructions at {pc:#x}")
    op, _, operands = text.partition(" ")
    args = [arg.strip() for arg in operands.split(",")]
    dst = args[0]
    code = _REGISTER.fullmatch(dst)
    pair, origin, maximum = False, None, None
    if text == "ACQBULK":
      return {"wait_pc": pc, "loads": loads, "parameter_ordinals": sorted({item["argument"] for item in loads})}
    if op == "LDG.E":
      address = _ADDRESS.fullmatch(args[1]) if len(args) == 2 else None
      if not code or not address or address[1] not in descriptors or int(address[2]) not in pointers:
        raise ValueError(f"unresolved pre-wait global load at {pc:#x}: {text}")
      ordinal, pointer_max = pointers[int(address[2])]
      displacement = int(address[3] or "0", 16)
      loads.append({"pc": pc, "argument": ordinal, "bytes": 4, "displacement": displacement,
                    "end_offset_max": None if pointer_max is None else pointer_max + displacement + 4})
    elif op in {"LDCU", "LDCU.64"} and re.fullmatch(r"UR\d+", dst):
      register = int(dst[2:])
      width = 2 if op == "LDCU.64" else 1
      for descriptor in tuple(descriptors):
        start = int(descriptor[2:])
        if start < register + width and register < start + 2:
          descriptors.discard(descriptor)
      src = _BANK.fullmatch(args[1]) if len(args) == 2 else None
      if width == 2 and src and bank_base == 0x380 and int(src[1], 16) == 0x358:
        descriptors.add(dst)
      continue
    elif op == "LDC.64":
      src = _BANK.fullmatch(args[1]) if len(args) == 2 else None
      if not src:
        raise ValueError(f"unresolved pre-wait bank load at {pc:#x}: {text}")
      pair = True
      if (ordinal := slots.get(int(src[1], 16))) is not None:
        origin = (ordinal, 0)
    elif op == "IMAD.WIDE.U32":
      base = _REGISTER.fullmatch(args[3]) if len(args) == 4 else None
      if not base or int(base[1]) not in pointers:
        raise ValueError(f"unresolved pre-wait pointer arithmetic at {pc:#x}: {text}")
      for operand in args[1:3]:
        reg = _REGISTER.fullmatch(operand)
        if reg and any(n <= int(reg[1]) < n + 2 for n in pointers):
          raise ValueError(f"pointer used as a pre-wait offset at {pc:#x}: {text}")
      ordinal, offset = pointers[int(base[1])]
      index_max, multiplier = bound(args[1]), bound(args[2])
      pair = True
      origin = (ordinal, None if None in (offset, index_max, multiplier) else offset + index_max * multiplier)
    elif op == "ISETP.GE.U32.AND" and re.fullmatch(r"P[0-7T]", dst):
      continue
    elif op == "VIMNMX.U32" and len(args) == 4 and args[3] == "PT":
      # The same assembler's min.u32 emits PT and max.u32 emits !PT.
      a, b = bound(args[1]), bound(args[2])
      maximum = min(_UINT32 if a is None else a, _UINT32 if b is None else b)
    elif op == "SHF.L.U32" and len(args) == 4 and args[3] == "RZ":
      a = bound(args[1])
      shift = bound(args[2]) if not _REGISTER.fullmatch(args[2]) else None
      if a is not None and shift is not None and shift < 32:
        maximum = min(_UINT32, (a << shift) + (a >> (32 - shift)))
    elif op not in _WORD_OPS:
      raise ValueError(f"unmodelled instruction before unconditional PDL wait at {pc:#x}: {text}")
    if not code:
      raise ValueError(f"unmodelled pre-wait destination at {pc:#x}: {text}")
    register = int(code[1])
    scalar_max.pop(register, None)
    if pair:
      scalar_max.pop(register + 1, None)
    for previous in tuple(pointers):
      if previous < register + (2 if pair else 1) and register < previous + 2:
        del pointers[previous]
    if origin is not None:
      pointers[register] = origin
    if maximum is not None:
      scalar_max[register] = maximum
  raise ValueError("compiled kernel has no unconditional PDL wait")
