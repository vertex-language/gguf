/// Split-shard GGUF write and `Checkpoint` loading tests.
package gguf_tests

import "env"
import "fs"
import "gguf"
import {
    ErrorKind,
    GgmlType,
    SplitOptions,
    TensorView,
    WriterBuilder,
} from "gguf"
import "process"

@cfg(feature = "mmap")
import { Checkpoint } from "gguf"

@test
func splitFilenameParsingAndFormatting() {
    let f = gguf.formatSplitFilename("Qwen3-32B-Q4_K_M", 2, 3)
    assertEq(f.asStr(), "Qwen3-32B-Q4_K_M-00002-of-00003.gguf")

    let parsed = gguf.parseSplitFilename(f.asStr()).unwrap()
    assertEq(parsed.prefix.asStr(), "Qwen3-32B-Q4_K_M")
    assertEq(parsed.index, 2)
    assertEq(parsed.count, 3)

    assert(gguf.parseSplitFilename("single.gguf").isNone())
    assert(gguf.parseSplitFilename("model-00004-of-00003.gguf").isNone())
    assert(gguf.parseSplitFilename("model-00000-of-00003.gguf").isNone())
}

@cfg(feature = "mmap")
@test
func splitCheckpointWriteAndLoadRoundTrip() {
    let dir = env.tempDir().join(format("vertex-gguf-split-{}", process.id()).asStr())
    fs.createDirAllBlocking(dir.asStr()).unwrap()

    let d0 = vec[0x11 as uint8; 64]
    let d1 = vec[0x22 as uint8; 64]
    let d2 = vec[0x33 as uint8; 64]
    let t0 = TensorView.new(GgmlType.F32, &[16], d0.asSlice()).unwrap()
    let t1 = TensorView.new(GgmlType.F32, &[16], d1.asSlice()).unwrap()
    let t2 = TensorView.new(GgmlType.F32, &[16], d2.asSlice()).unwrap()

    var b = WriterBuilder.new()
        .withString("general.architecture", "gemma3")
        .withString("general.name", "split-demo")
        .withU32("gemma3.block_count", 3)
    b.addTensor("blk.0.weight", &t0).unwrap()
    b.addTensor("blk.1.weight", &t1).unwrap()
    b.addTensor("blk.2.weight", &t2).unwrap()

    // Force 1 tensor per shard -> 3 shards total
    let split = SplitOptions.new().withMaxShardSize(64)
    let paths = b.writeSplitToDirBlocking(dir.asStr(), "demo", &split).unwrap()
    assertEq(paths.len(), 3)

    // 1. Open via shard 1
    let c1 = Checkpoint.openBlocking(paths[0].asStr()).unwrap()
    assertEq(c1.shardCount(), 3)
    assertEq(c1.len(), 3)
    assertEq(c1.header().arch().unwrap(), "gemma3")
    assertEq(c1.header().archU32("block_count").unwrap(), 3)
    assertEq(c1.tensor("blk.0.weight").unwrap().data(), d0.asSlice())
    assertEq(c1.tensor("blk.1.weight").unwrap().data(), d1.asSlice())
    assertEq(c1.tensor("blk.2.weight").unwrap().data(), d2.asSlice())

    // 2. Open via shard 2 (auto-discovers all 3 shards, shard 0 still provides header)
    let c2 = Checkpoint.openBlocking(paths[1].asStr()).unwrap()
    assertEq(c2.shardCount(), 3)
    assertEq(c2.header().getString("general.name").unwrap(), "split-demo")
    assertEq(c2.tensor("blk.2.weight").unwrap().data(), d2.asSlice())

    // 3. Open via directory path
    let c3 = Checkpoint.openBlocking(dir.asStr()).unwrap()
    assertEq(c3.shardCount(), 3)
    assertEq(c3.len(), 3)

    // 4. Adding an unrelated .gguf in the same directory makes directory open ambiguous
    let extra = dir.join("other-quant.gguf")
    WriterBuilder.new().withString("general.architecture", "llama").writeToFileBlocking(extra.asStr()).unwrap()
    assertEq(Checkpoint.openBlocking(dir.asStr()).unwrapErr().kind(), ErrorKind.AmbiguousDirectory)
    let _ = fs.removeFileBlocking(extra.asStr())

    // 5. Removing shard 3 makes opening shard 1 fail with InvalidSplit
    let _ = fs.removeFileBlocking(paths[2].asStr())
    assertEq(Checkpoint.openBlocking(paths[0].asStr()).unwrapErr().kind(), ErrorKind.InvalidSplit)

    // Cleanup
    let _ = fs.removeFileBlocking(paths[0].asStr())
    let _ = fs.removeFileBlocking(paths[1].asStr())
    let _ = fs.removeDirBlocking(dir.asStr())
}
