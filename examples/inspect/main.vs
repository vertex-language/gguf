/// CLI tool to inspect any `.gguf` file or split GGUF checkpoint.
///
/// Run:
///   vertex run ./examples/inspect -- path/to/model.gguf
package main

import "env"
import "gguf"
import { ParseOptions } from "gguf"

@cfg(feature = "mmap")
import { Checkpoint } from "gguf"

@cfg(not(feature = "mmap"))
import { LazyFile } from "gguf"

@cfg(feature = "mmap")
func inspect(path: &string) -> gguf.Result<()> {
    let opts = ParseOptions.new().withSkipLargeArrays(true)
    let ckpt = Checkpoint.openWithBlocking(path, &opts)?
    let h = ckpt.header()
    println("GGUF v{} (alignment={}, shards={}, tensors={})", h.version(), h.alignment(), ckpt.shardCount(), ckpt.len())
    if let Some(arch) = h.arch() {
        println("  architecture: {arch}")
    }
    if let Some(name) = h.getString("general.name") {
        println("  name:         {name}")
    }
    if let Some(ctx) = h.archU64("context_length") {
        println("  context:      {ctx}")
    }
    if let Some(layers) = h.archU64("block_count") {
        println("  layers:       {layers}")
    }
    let names = ckpt.names()
    var i: uint = 0
    while i < names.len() {
        let info = ckpt.info(names[i].asStr()).unwrap()
        println(
            "  {} : {} shape={:?} ({} bytes)",
            info.name(),
            info.ggmlType().asStr(),
            info.shape(),
            info.nbytes(),
        )
        i += 1
    }
    Ok(())
}

@cfg(not(feature = "mmap"))
func inspect(path: &string) -> gguf.Result<()> {
    let opts = ParseOptions.new().withSkipLargeArrays(true)
    let file = LazyFile.openWithBlocking(path, &opts)?
    let h = file.header()
    println("GGUF v{} (alignment={}, tensors={})", h.version(), h.alignment(), file.len())
    if let Some(arch) = h.arch() {
        println("  architecture: {arch}")
    }
    let names = file.names()
    var i: uint = 0
    while i < names.len() {
        let info = file.info(names[i].asStr()).unwrap()
        println(
            "  {} : {} shape={:?} ({} bytes)",
            info.name(),
            info.ggmlType().asStr(),
            info.shape(),
            info.nbytes(),
        )
        i += 1
    }
    Ok(())
}

func main() {
    let args = env.args()
    if args.len() < 2 {
        eprintln("usage: vertex run ./examples/inspect -- <model.gguf>")
        return
    }
    match inspect(args[1].asStr()) {
        Ok(()) => {}
        Err(e) => eprintln("error: {e}")
    }
}
