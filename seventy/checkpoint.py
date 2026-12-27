"""Read tensors from a safetensors checkpoint: one file, a sharded set with an index file, or the safetensors files
of a folder without an index (as Mistral's consolidated-*.safetensors)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .nvfp4 import Nvfp4Weight


def csf_decode(fixed: torch.Tensor, exceptions: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """NVFP4 block scales [rows, cols] (FP8 E4M3 bytes as uint8) from their CSF code, as in the ModelOpt checkpoints
    of nvidia (weight_scale.nvfp4_csf_fixed and weight_scale.nvfp4_csf_exceptions). The rows go in blocks of
    rows / fixed.shape[0]. Each row of fixed holds the base byte of each row of its block, then one 4-bit offset per
    scale (the first scale in the low nibble): scale = base + offset. Each exception is (scale << 24) | index into
    the flat scales, for scales that the base and offset do not reach. Lossless; checked byte for byte against the
    plain scales of the same tensors."""
    blocks = fixed.shape[0]
    per = rows // blocks
    if per * blocks != rows or fixed.shape[1] != per + per * cols // 2:
        raise ValueError(f"CSF code {tuple(fixed.shape)} does not match scales [{rows}, {cols}]")
    fixed = fixed.view(torch.uint8)
    base = fixed[:, :per].to(torch.int32)
    body = fixed[:, per:]
    offsets = torch.stack(((body & 15), (body >> 4)), dim=-1).reshape(blocks, per, cols).to(torch.int32)
    out = (base[:, :, None] + offsets).reshape(-1)
    exc = exceptions.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    out[exc & 0xFFFFFF] = (exc >> 24).to(torch.int32)
    return out.to(torch.uint8).view(rows, cols)


class _AliasHandle:
    """A safetensors handle that reads one tensor under another name (Checkpoint.add_alias)."""

    def __init__(self, handle, name: str):
        self.handle, self.name = handle, name

    def get_slice(self, _alias: str):
        return self.handle.get_slice(self.name)

    def get_tensor(self, _alias: str):
        return self.handle.get_tensor(self.name)


class Checkpoint:
    """Lazy access to the tensors of a checkpoint folder. Only the requested tensors or slices are read. A GGUF folder
    (config.is_gguf_folder) opens as a gguf.GGUFCheckpoint, which has the same reading methods."""

    def __new__(cls, path: str | Path):
        from .config import is_gguf_folder

        p = Path(path)
        if is_gguf_folder(p):
            from .gguf import open_checkpoint

            return open_checkpoint(p)
        return super().__new__(cls)

    def __init__(self, path: str | Path):
        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        single = self.path / "model.safetensors"
        self._files: dict[str, Path] = {}
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            self._files = {name: self.path / file for name, file in weight_map.items()}
        elif single.is_file():
            with safe_open(single, framework="pt") as f:
                self._files = {name: single for name in f.keys()}
        elif sorted(self.path.glob("*.safetensors")):
            for file in sorted(self.path.glob("*.safetensors")):
                with safe_open(file, framework="pt") as f:
                    self._files.update({name: file for name in f.keys()})
        else:
            raise FileNotFoundError(f"no model.safetensors, model.safetensors.index.json or other safetensors files "
                                    f"in {self.path}")
        self._handles: dict[Path, object] = {}
        self._aliases: dict[str, str] = {}
        self._headers: dict[Path, tuple[int, dict]] = {}

    def add_alias(self, alias: str, name: str) -> None:
        """Make tensor `name` readable as `alias` too (for example a weight stored without the ".weight" suffix that
        Linear expects)."""
        self._files[alias] = self._files[name]
        self._aliases[alias] = name

    def __contains__(self, name: str) -> bool:
        return name in self._files

    def names(self, prefix: str = "") -> list[str]:
        return sorted(n for n in self._files if n.startswith(prefix))

    @property
    def text_prefix(self) -> str:
        """Prefix of the text model's tensors: "model.language_model." in multimodal checkpoints, else "model."."""
        if any(n.startswith("model.language_model.") for n in self._files):
            return "model.language_model."
        return "model."

    def _handle(self, name: str):
        try:
            file = self._files[name]
        except KeyError:
            raise KeyError(f"tensor {name} is not in the checkpoint at {self.path}") from None
        handle = self._handles.get(file)
        if handle is None:
            handle = safe_open(file, framework="pt")
            self._handles[file] = handle
        real = self._aliases.get(name)
        return handle if real is None else _AliasHandle(handle, real)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._handle(name).get_slice(name).get_shape())

    def tensor_span(self, name: str) -> tuple[str, int, int]:
        """(file path, byte offset in the file, bytes) of a tensor's data, from the safetensors header of its file:
        where the expert disk tier reads an expert (seventy.model.expert_disk)."""
        real = self._aliases.get(name, name)
        file = self._files[name]
        if file not in self._headers:
            with open(file, "rb") as f:
                size = int.from_bytes(f.read(8), "little")
                self._headers[file] = (8 + size, json.loads(f.read(size)))
        start, meta = self._headers[file]
        a, z = meta[real]["data_offsets"]
        return str(file), start + a, z - a

    def tensor(self, name: str) -> torch.Tensor:
        return self._handle(name).get_tensor(name)

    def rows(self, name: str, start: int, stop: int) -> torch.Tensor:
        """Rows [start, stop) of a tensor (dimension 0)."""
        return self._handle(name).get_slice(name)[start:stop]

    def cols(self, name: str, start: int, stop: int) -> torch.Tensor:
        """Columns [start, stop) of a tensor of two or more dimensions (dimension 1)."""
        return self._handle(name).get_slice(name)[:, start:stop]

    def kind(self, module: str) -> str:
        """The weight format of a linear module: "nvfp4" (compressed-tensors: weight_packed, weight_scale and
        weight_global_scale), "modelopt-nvfp4" (weight as packed uint8, weight_scale, weight_scale_2; the block
        scales may be CSF-coded), "fp8" (FP8 E4M3 weight with one FP32 scale per tensor or per row), "mxfp8" (FP8
        E4M3 weight with one power-of-two scale per 32 columns; also a 16-bit weight with a power-of-two
        qscale_weight per 32 columns, as Mistral's checkpoints store it, see mxfp8_blocks), "fp8-block" (FP8 E4M3
        weight with one FP32 scale per square block, weight_scale_inv: Hugging Face fine-grained FP8) or "dense"."""
        if f"{module}.weight_packed" in self._files:
            return "nvfp4"
        if f"{module}.weight_scale_inv" in self._files:
            return "fp8-block"
        if f"{module}.weight_scale_2" in self._files:
            return "modelopt-nvfp4"
        if f"{module}.weight_scale" in self._files:
            weight = self._slice(f"{module}.weight").get_dtype()
            scale = self._slice(f"{module}.weight_scale").get_dtype()
            if weight == "F8_E4M3":
                return "mxfp8" if scale == "U8" else "fp8"
        if f"{module}.qscale_weight" in self._files:
            return "mxfp8"
        return "dense"

    def is_nvfp4(self, module: str) -> bool:
        return self.kind(module) in ("nvfp4", "modelopt-nvfp4")

    def has_masters(self, module: str) -> bool:
        """Whether an "mxfp8" module holds 16-bit master weights with a power-of-two FP8 scale per 32 columns
        (qscale_weight, Mistral's format), not FP8 values: linear_part gives the masters (exact), mxfp8_blocks the FP8
        values that Mistral's reference serves (rounded from the masters: lossy)."""
        return f"{module}.qscale_weight" in self._files and f"{module}.weight_scale" not in self._files

    def out_rows(self, module: str) -> int:
        """Rows (output features) of a linear module's weight, in any format."""
        name = f"{module}.weight_packed" if f"{module}.weight_packed" in self._files else f"{module}.weight"
        return self.shape(name)[0]

    def _slice(self, name: str):
        return self._handle(name).get_slice(name)

    def nvfp4(self, module: str) -> Nvfp4Weight:
        """The NVFP4 weight of a linear module, for example "model.language_model.layers.0.mlp.up_proj"."""
        return self.nvfp4_part(module)

    def nvfp4_part(
        self, module: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None
    ) -> Nvfp4Weight:
        """Rows and columns [start, stop) of an NVFP4 weight, read without loading the rest of it (CSF-coded block
        scales are decoded whole first). ModelOpt's weight_scale_2 multiplies where compressed-tensors'
        weight_global_scale divides, so the global scale of a ModelOpt weight is 1 / weight_scale_2."""
        modelopt = self.kind(module) == "modelopt-nvfp4"
        packed_name = f"{module}.weight" if modelopt else f"{module}.weight_packed"
        n, half_k = self.shape(packed_name)
        r0, r1 = rows if rows is not None else (0, n)
        c0, c1 = cols if cols is not None else (0, 2 * half_k)
        if c0 % 16 or c1 % 16:
            raise ValueError(f"column slice [{c0}, {c1}) of {module} is not aligned to groups of 16")
        packed = self._slice(packed_name)[r0:r1, c0 // 2 : c1 // 2]
        if f"{module}.weight_scale" in self._files:
            scales = self._slice(f"{module}.weight_scale")[r0:r1, c0 // 16 : c1 // 16]
        else:
            scales = csf_decode(self.tensor(f"{module}.weight_scale.nvfp4_csf_fixed"),
                                self.tensor(f"{module}.weight_scale.nvfp4_csf_exceptions"), n, 2 * half_k // 16)
            scales = scales[r0:r1, c0 // 16 : c1 // 16]
        if modelopt:
            global_scale = 1.0 / float(self.tensor(f"{module}.weight_scale_2").float().reshape(-1)[0])
        else:
            global_scale = float(self.tensor(f"{module}.weight_global_scale").reshape(-1)[0])
        return Nvfp4Weight(packed=packed.contiguous(), scales=scales.contiguous().view(torch.uint8),
                           global_scale=global_scale)

    def fp8_part(self, module: str, rows: tuple[int, int] | None = None,
                 cols: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(E4M3 bytes uint8 [rows, cols], FP32 scale per row) of an "fp8" module, as stored."""
        weight = self.dense_part(f"{module}.weight", rows=rows, cols=cols).view(torch.uint8)
        scale = self.tensor(f"{module}.weight_scale").float().reshape(-1)
        if scale.numel() == 1:
            return weight, scale.expand(weight.shape[0]).clone()
        r0, r1 = rows if rows is not None else (0, scale.numel())
        return weight, scale[r0:r1].clone()

    def mxfp8_rows(self, module: str, rows: tuple[int, int] | None = None,
                   cols: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """An "mxfp8" module as FP8 E4M3 with one scale per row: (E4M3 bytes uint8, FP32 row scale = the row's
        largest block scale). Each block's values move by its exponent below the largest, which rounds the smallest
        values of the lower blocks to E4M3 subnormals."""
        values, exponents = self.mxfp8_blocks(module, rows=rows, cols=cols)
        weight = values.view(torch.float8_e4m3fn).float()
        e = exponents.float() - 127.0
        top = e.amax(dim=1, keepdim=True)
        n, k = weight.shape
        shifted = (weight.view(n, -1, 32) * torch.exp2(e - top)[..., None]).view(n, k)
        return shifted.to(torch.float8_e4m3fn).view(torch.uint8), torch.exp2(top.reshape(-1))

    def mxfp8_blocks(self, module: str, rows: tuple[int, int] | None = None,
                     cols: tuple[int, int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(E4M3 bytes uint8 [rows, cols], E8M0 exponent bytes uint8 [rows, cols / 32]) of an "mxfp8" module. An
        FP8 weight with weight_scale is read as stored. A 16-bit weight with a power-of-two qscale_weight (Mistral's
        checkpoints: the master weight and the scale that serving quantizes it with) becomes
        fp8_e4m3(clamp(w / s, -448, 448)), round to nearest even, as Mistral's reference serves it."""
        name = f"{module}.weight_scale" if f"{module}.weight_scale" in self._files else f"{module}.qscale_weight"
        shape = self.shape(name)
        r0, r1 = rows if rows is not None else (0, shape[0])
        c0, c1 = cols if cols is not None else (0, 32 * shape[1])
        if c0 % 32 or c1 % 32:
            raise ValueError(f"column slice [{c0}, {c1}) of {module} is not aligned to MXFP8 blocks of 32")
        if name.endswith(".weight_scale"):
            codes = self.dense_part(f"{module}.weight", rows=(r0, r1), cols=(c0, c1)).view(torch.uint8)
            return codes, self._slice(name)[r0:r1, c0 // 32 : c1 // 32].view(torch.uint8)
        scale = self._slice(name)[r0:r1, c0 // 32 : c1 // 32].float()
        exponents = torch.log2(scale)
        if not torch.equal(exponents, exponents.round()):
            raise ValueError(f"{name} holds scales that are not powers of two")
        weight = self.dense_part(f"{module}.weight", rows=(r0, r1), cols=(c0, c1)).float()
        scaled = (weight.view(r1 - r0, -1, 32) / scale[..., None]).clamp(-448.0, 448.0)
        codes = scaled.to(torch.float8_e4m3fn).view(r1 - r0, c1 - c0).view(torch.uint8)
        return codes, (exponents + 127.0).to(torch.uint8)

    def _mxfp8_values(self, module: str, rows: tuple[int, int] | None,
                      cols: tuple[int, int] | None) -> torch.Tensor:
        """The FP32 values of an "mxfp8" module: E4M3 values times their block scales (exact)."""
        codes, exponents = self.mxfp8_blocks(module, rows=rows, cols=cols)
        values = codes.view(torch.float8_e4m3fn).float()
        scale = torch.exp2(exponents.float() - 127.0)
        return (values.view(values.shape[0], -1, 32) * scale[..., None]).view(values.shape)

    def linear_part(self, module: str, rows: tuple[int, int] | None = None,
                    cols: tuple[int, int] | None = None) -> torch.Tensor:
        """Rows and columns [start, stop) of a linear module's weight that is not NVFP4: dense as stored, or FP8,
        block-scaled FP8 and MXFP8 dequantized to FP32 (exact: E4M3 values times their scales). A module with master
        weights (has_masters) gives the masters as stored (not their FP8 serving form)."""
        kind = self.kind(module)
        if kind == "mxfp8" and not self.has_masters(module):
            return self._mxfp8_values(module, rows, cols)
        weight = self.dense_part(f"{module}.weight", rows=rows, cols=cols)
        if kind == "dense" or kind == "mxfp8":
            return weight
        values = weight.float()
        if kind == "fp8-block":
            scale = self.tensor(f"{module}.weight_scale_inv").float()
            n, k = self.shape(f"{module}.weight")
            block = -(-n // scale.shape[0])
            r0, r1 = rows if rows is not None else (0, n)
            c0, c1 = cols if cols is not None else (0, k)
            rs = torch.arange(r0, r1) // block
            cs = torch.arange(c0, c1) // block
            return values * scale[rs][:, cs]
        scale = self.tensor(f"{module}.weight_scale").float()
        if scale.numel() == 1:
            return values * scale.reshape(())
        r0, r1 = rows if rows is not None else (0, scale.shape[0])
        return values * scale.reshape(-1)[r0:r1, None]

    def dense_part(
        self, name: str, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None
    ) -> torch.Tensor:
        """Rows and columns [start, stop) of a dense tensor of two or more dimensions."""
        shape = self.shape(name)
        r0, r1 = rows if rows is not None else (0, shape[0])
        c0, c1 = cols if cols is not None else (0, shape[1])
        return self._handle(name).get_slice(name)[r0:r1, c0:c1]

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> "Checkpoint":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
