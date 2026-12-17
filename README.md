# gguf

Zero-copy GGUF v2/v3 reader, writer, and split-model checkpoint loader for [Vertex](https://github.com/vertex-language/vertex), with zero external dependencies and full quantization type layout validation.

## Installation

Install [Vertex](https://github.com/vertex-language/vertex) if you haven't yet:

```bash
# Linux and macOS
curl -fsSL https://vertex-language.github.io/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://vertex-language.github.io/install.ps1 | iex
```

Then add `gguf` to your module:

```bash
vertex add gguf
```

## Usage

```vertex
import "gguf"
import { Checkpoint } from "gguf"

func inspectModel(path: &string) -> gguf.Result<()> {
    let ckpt = Checkpoint.openBlocking(path)?
    let h = ckpt.header()

    println("arch:    {}", h.arch().unwrapOr("unknown"))
    println("layers:  {:?}", h.archU32("block_count"))
    println("context: {:?}", h.archU64("context_length"))
    println("tensors: {} across {} shard(s)", ckpt.len(), ckpt.shardCount())

    let emb = ckpt.tensor("token_embd.weight")?
    println("token_embd: {} shape={:?} ({} bytes)", emb.ggmlType().asStr(), emb.shape(), emb.nbytes())
    Ok(())
}
```

Or add `gguf` manually in `vs.mod`:

```pkl
deps {
    gguf = "*"
}
```

### Features

- `mmap` *(default)* — enables zero-copy memory-mapped `MmapFile` and unified single/split-shard `Checkpoint` loading via `std/fs.Mmap`. Disable with `--no-default-features` for buffer (`Gguf`), streaming (`LazyFile`), and writer-only builds.

### Fast Header Inspection and Buffer Deserialization

Read only the header with `withSkipLargeArrays(true)` to avoid allocating 256k-entry vocabulary arrays when inspecting metadata, or parse in-memory slices with zero copies:

```vertex
import "gguf"
import { Gguf, ParseOptions } from "gguf"

func quickInspect(path: &string) -> gguf.Result<()> {
    let opts = ParseOptions.new().withSkipLargeArrays(true)
    let header = gguf.readFileHeaderWithBlocking(path, &opts)?
    println("gguf v{}, {} tensors, alignment={}", header.version(), header.len(), header.alignment())
    Ok(())
}

func fromMemory(bytes: &[uint8]) -> gguf.Result<()> {
    let g = Gguf.deserialize(bytes)?
    let norm = g.tensor("output_norm.weight")?
    println("output_norm: {} bytes", norm.nbytes())
    Ok(())
}
```

### Writing Single and Split GGUF v3 Files

Serialize aligned GGUF v3 files atomically to disk, or split large models across `*-00001-of-0000N.gguf` shards with automatic `split.*` metadata:

```vertex
import "gguf"
import { GgmlType, TensorView, WriterBuilder, SplitOptions } from "gguf"

func saveModel(embBytes: &[uint8], normBytes: &[uint8]) -> gguf.Result<()> {
    let emb = TensorView.new(GgmlType.Q4_K, &[4096, 32000], embBytes)?
    let norm = TensorView.new(GgmlType.F32, &[4096], normBytes)?

    var builder = WriterBuilder.new()
        .withAlignment(32)
        .withString("general.architecture", "llama")
        .withString("general.name", "demo-model")
        .withU32("llama.block_count", 1)
        .withU32("llama.embedding_length", 4096)

    builder.addTensor("token_embd.weight", &emb)?
    builder.addTensor("output_norm.weight", &norm)?
    builder.writeToFileBlocking("demo.gguf")?

    let split = SplitOptions.new().withMaxShardSize(4 * 1024 * 1024 * 1024)
    let _paths = builder.writeSplitToDirBlocking("./out", "demo", &split)?
    Ok(())
}
```

## Examples

```bash
vertex run ./examples/inspect -- path/to/model.gguf
```

## Testing

```bash
vertex test
```

## License

MIT — see [LICENSE](LICENSE).
