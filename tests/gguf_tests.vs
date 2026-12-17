/// Comprehensive unit tests for `gguf` types, metadata, alignment, security,
/// readers, and writers.
package gguf_tests

import "env"
import "fs"
import "gguf"
import {
    ErrorKind,
    GgmlType,
    Gguf,
    LazyFile,
    MetaArray,
    MetaValue,
    ParseOptions,
    TensorView,
    ValueType,
    WriterBuilder,
} from "gguf"
import "path"
import "process"

@cfg(feature = "mmap")
import { Checkpoint, MmapFile } from "gguf"

@test
func ggmlTypeIdsAndLayoutMath() {
    let allIds: [uint32; 37] = [
        0, 1, 2, 3, 6, 7, 8, 9,
        10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30,
        34, 35, 39, 40, 41, 42, 43, 143,
    ]
    var i: uint = 0
    while i < allIds.len() {
        let id = allIds[i]
        let t = GgmlType.fromU32(id).unwrap()
        assertEq(t.toU32(), id)
        assert(t.blockSize() >= 1)
        assert(t.typeSize() >= 1)
        i += 1
    }

    // Deprecated/removed IDs must fail with UnsupportedType.
    assertEq(GgmlType.fromU32(4).unwrapErr().kind(), ErrorKind.UnsupportedType)
    assertEq(GgmlType.fromU32(5).unwrapErr().kind(), ErrorKind.UnsupportedType)
    assertEq(GgmlType.fromU32(31).unwrapErr().kind(), ErrorKind.UnsupportedType)
    assertEq(GgmlType.fromU32(999).unwrapErr().kind(), ErrorKind.UnsupportedType)

    // Exact byte-size verification for key quantization and float types.
    assertEq(GgmlType.F32.nbytes(&[4, 3]).unwrap(), 48)
    assertEq(GgmlType.BF16.nbytes(&[128, 64]).unwrap(), 16384)
    assertEq(GgmlType.F8_E4M3.nbytes(&[16, 8]).unwrap(), 128)
    assertEq(GgmlType.Q4_0.nbytes(&[64, 10]).unwrap(), 360)       // 2 * 18 * 10
    assertEq(GgmlType.Q8_0.nbytes(&[32, 4]).unwrap(), 136)        // 1 * 34 * 4
    assertEq(GgmlType.Q4_K.nbytes(&[256, 8]).unwrap(), 1152)      // 1 * 144 * 8
    assertEq(GgmlType.Q5_K.nbytes(&[512, 2]).unwrap(), 704)       // 2 * 176 * 2
    assertEq(GgmlType.Q6_K.nbytes(&[256, 3]).unwrap(), 630)       // 1 * 210 * 3
    assertEq(GgmlType.MXFP4.nbytes(&[32, 2]).unwrap(), 34)        // 1 * 17 * 2
    assertEq(GgmlType.NVFP4.nbytes(&[64, 2]).unwrap(), 72)        // 1 * 36 * 2
    assertEq(GgmlType.Q1_0.nbytes(&[128, 1]).unwrap(), 18)
    assertEq(GgmlType.Q2_0.nbytes(&[64, 1]).unwrap(), 18)
    assertEq(GgmlType.PTQ1_0.nbytes(&[128, 1]).unwrap(), 28)

    // 0-D scalar tensor: valid for scalar types, invalid for quantized types.
    assertEq(GgmlType.F32.nbytes(&[]).unwrap(), 4)
    assertEq(GgmlType.Q4_K.nbytes(&[]).unwrapErr().kind(), ErrorKind.InvalidDimensions)

    // Non-divisible innermost dim ne0 rejected.
    assertEq(GgmlType.Q4_K.nbytes(&[100, 4]).unwrapErr().kind(), ErrorKind.InvalidDimensions)

    // Dimension > int64.MAX rejected, >4 dims rejected, overflow rejected.
    assertEq(GgmlType.F32.nbytes(&[9223372036854775808]).unwrapErr().kind(), ErrorKind.InvalidDimensions)
    assertEq(GgmlType.F32.nbytes(&[1, 1, 1, 1, 1]).unwrapErr().kind(), ErrorKind.InvalidDimensions)
    assertEq(GgmlType.F32.nbytes(&[4294967296, 4294967296]).unwrapErr().kind(), ErrorKind.IntegerOverflow)
}

@test
func ggmlDimsVsRowMajorShape() {
    let f32Bytes = vec[0 as uint8; 12 * 4]
    // GGML order: [ne0=4, ne1=3] -> row-major shape [3, 4]
    let v1 = TensorView.new(GgmlType.F32, &[4, 3], f32Bytes.asSlice()).unwrap()
    assertEq(v1.ggmlDims().len(), 2)
    assertEq(v1.ggmlDims()[0], 4)
    assertEq(v1.ggmlDims()[1], 3)
    assertEq(v1.shape().len(), 2)
    assertEq(v1.shape()[0], 3)
    assertEq(v1.shape()[1], 4)
    assertEq(v1.numElements(), 12)

    // Row-major constructor reverses [3, 4] into GGML [4, 3]
    let v2 = TensorView.fromRowMajor(GgmlType.F32, &[3, 4], f32Bytes.asSlice()).unwrap()
    assertEq(v2.ggmlDims().len(), 2)
    assertEq(v2.ggmlDims()[0], 4)
    assertEq(v2.ggmlDims()[1], 3)
    assertEq(v2.shape().len(), 2)
    assertEq(v2.shape()[0], 3)
    assertEq(v2.shape()[1], 4)
}

@test
func allThirteenMetadataValueTypesRoundTrip() {
    let f32Data = vec[1 as uint8; 16]
    let tv = TensorView.new(GgmlType.F32, &[4], f32Data.asSlice()).unwrap()

    var nested: Vec<MetaArray> = Vec.new()
    nested.push(MetaArray.Int32(vec[1, 2]))
    nested.push(MetaArray.Int32(vec[3, 4, 5]))

    var b = WriterBuilder.new()
        .withString("general.architecture", "qwen3")
        .withString("general.name", "café-model-日本語")
        .withU8("test.u8", 250)
        .withI8("test.i8", -42)
        .withU16("test.u16", 65000)
        .withI16("test.i16", -12345)
        .withU32("qwen3.block_count", 28)
        .withI32("test.i32", -999999)
        .withF32("qwen3.rope.freq_base", 1000000.0)
        .withBool("test.bool_t", true)
        .withBool("test.bool_f", false)
        .withU64("qwen3.context_length", 32768)
        .withI64("test.i64", -1234567890123)
        .withF64("test.f64", 3.141592653589793)
        .withArray("tokenizer.ggml.tokens", MetaArray.String(vec[String.from("<bos>"), String.from("hello"), String.from("world")]))
        .withArray("tokenizer.ggml.scores", MetaArray.Float32(vec[0.0, -1.5, -2.25]))
        .withArray("test.empty_arr", MetaArray.Uint32(Vec.new()))
        .withArray("test.nested", MetaArray.Nested(nested))

    b.addTensor("norm.weight", &tv).unwrap()
    let bytes = b.toBytes().unwrap()

    let g = Gguf.deserialize(bytes.asSlice()).unwrap()
    let h = g.header()
    assertEq(h.version(), 3)
    assertEq(h.alignment(), 32)
    assertEq(h.arch().unwrap(), "qwen3")
    assertEq(h.getString("general.name").unwrap(), "café-model-日本語")
    assertEq(h.getU32("test.u8").unwrap(), 250)
    assertEq(h.getI32("test.i8").unwrap(), -42)
    assertEq(h.getU32("test.u16").unwrap(), 65000)
    assertEq(h.getI32("test.i16").unwrap(), -12345)
    assertEq(h.archU32("block_count").unwrap(), 28)
    assertEq(h.archU64("block_count").unwrap(), 28)
    assertEq(h.archU64("context_length").unwrap(), 32768)
    assertEq(h.archU32("context_length").unwrap(), 32768)
    assertEq(h.getI32("test.i32").unwrap(), -999999)
    assertEq(h.archF32("rope.freq_base").unwrap(), 1000000.0)
    assertEq(h.getBool("test.bool_t").unwrap(), true)
    assertEq(h.getBool("test.bool_f").unwrap(), false)
    assertEq(h.getI64("test.i64").unwrap(), -1234567890123)
    assertEq(h.getF64("test.f64").unwrap(), 3.141592653589793)

    let toks = h.getStringArray("tokenizer.ggml.tokens").unwrap()
    assertEq(toks.len(), 3)
    assertEq(toks[1].asStr(), "hello")
    assertEq(h.getF32Array("tokenizer.ggml.scores").unwrap().len(), 3)
    assertEq(h.getU32Array("test.empty_arr").unwrap().len(), 0)

    let view = g.tensor("norm.weight").unwrap()
    assertEq(view.data(), f32Data.asSlice())
}

@test
func skipLargeArraysPreservesDataStartAndSmallArrays() {
    var bigVocab: Vec<string> = Vec.withCapacity(200)
    var i: uint = 0
    while i < 200 {
        bigVocab.push(format("tok_{i}"))
        i += 1
    }
    let payload = vec[42 as uint8; 144] // 1 Q4_K block = 256 elems = 144 bytes
    let tv = TensorView.new(GgmlType.Q4_K, &[256], payload.asSlice()).unwrap()

    var b = WriterBuilder.new()
        .withString("general.architecture", "llama")
        .withArray("general.tags", MetaArray.String(vec[String.from("llm"), String.from("chat")]))
        .withArray("tokenizer.ggml.tokens", MetaArray.String(bigVocab))
    b.addTensor("blk.0.attn_q.weight", &tv).unwrap()
    let bytes = b.toBytes().unwrap()

    let full = Gguf.deserialize(bytes.asSlice()).unwrap()
    let opts = ParseOptions.new().withSkipArraysOver(10)
    let fast = Gguf.deserializeWith(bytes.asSlice(), &opts).unwrap()

    assertEq(fast.header().dataStart(), full.header().dataStart())
    // Small array still decoded
    assertEq(fast.header().getStringArray("general.tags").unwrap().len(), 2)
    // Large array skipped but exact length preserved
    match fast.header().get("tokenizer.ggml.tokens").unwrap() {
        MetaValue.SkippedArray { elemType, len } => {
            assertEq(*elemType, ValueType.String)
            assertEq(*len, 200)
        }
        _ => panic("expected SkippedArray")
    }
    assertEq(fast.tensor("blk.0.attn_q.weight").unwrap().data(), payload.asSlice())
}

@test
func customAlignmentMetadataOnlyAndMixedQuantTensors() {
    // 1. Metadata-only file (tensor_count = 0)
    let metaOnly = WriterBuilder.new()
        .withString("general.architecture", "gemma3")
        .toBytes()
        .unwrap()
    let g0 = Gguf.deserialize(metaOnly.asSlice()).unwrap()
    assertEq(g0.len(), 0)
    assert(g0.isEmpty())

    // 2. Custom alignment (64 bytes) with 0-D scalar + Q4_K + Q6_K + NVFP4 + BF16
    let dScalar = vec[0x3f as uint8, 0x80, 0x00, 0x00]
    let dQ4k = vec[0x11 as uint8; 144]
    let dQ6k = vec[0x22 as uint8; 210]
    let dNvfp4 = vec[0x33 as uint8; 36]
    let dBf16 = vec[0x44 as uint8; 8]

    let t0 = TensorView.new(GgmlType.F32, &[], dScalar.asSlice()).unwrap()
    let t1 = TensorView.new(GgmlType.Q4_K, &[256, 1], dQ4k.asSlice()).unwrap()
    let t2 = TensorView.new(GgmlType.Q6_K, &[256], dQ6k.asSlice()).unwrap()
    let t3 = TensorView.new(GgmlType.NVFP4, &[64], dNvfp4.asSlice()).unwrap()
    let t4 = TensorView.new(GgmlType.BF16, &[2, 2], dBf16.asSlice()).unwrap()

    var b = WriterBuilder.new().withAlignment(64)
    b.addTensor("scalar", &t0).unwrap()
    b.addTensor("q4k", &t1).unwrap()
    b.addTensor("q6k", &t2).unwrap()
    b.addTensor("nvfp4", &t3).unwrap()
    b.addTensor("bf16", &t4).unwrap()

    let bytes = b.toBytes().unwrap()
    let g = Gguf.deserialize(bytes.asSlice()).unwrap()
    assertEq(g.header().alignment(), 64)
    assertEq(g.header().dataStart() % 64, 0)
    assertEq(g.tensor("scalar").unwrap().data(), dScalar.asSlice())
    assertEq(g.tensor("q4k").unwrap().data(), dQ4k.asSlice())
    assertEq(g.tensor("q6k").unwrap().data(), dQ6k.asSlice())
    assertEq(g.tensor("nvfp4").unwrap().data(), dNvfp4.asSlice())
    assertEq(g.tensor("bf16").unwrap().data(), dBf16.asSlice())
}

@test
func corruptionAndSecurityValidation() {
    // Bad magic
    let badMagic: [uint8; 24] = [0; 24]
    assertEq(Gguf.deserialize(&badMagic[..]).unwrapErr().kind(), ErrorKind.InvalidMagic)

    // Version 1 rejected
    var v1: Vec<uint8> = vec[0x47, 0x47, 0x55, 0x46, 1, 0, 0, 0]
    var z: uint = 0
    while z < 16 { v1.push(0); z += 1 }
    assertEq(Gguf.deserialize(v1.asSlice()).unwrapErr().kind(), ErrorKind.UnsupportedVersion)

    // Version 4 rejected
    var v4 = v1.clone()
    v4[4] = 4
    assertEq(Gguf.deserialize(v4.asSlice()).unwrapErr().kind(), ErrorKind.UnsupportedVersion)

    // Big-endian v3 (0x03000000 LE = [0, 0, 0, 3]) rejected as UnsupportedEndianness
    var be3 = v1.clone()
    be3[4] = 0
    be3[7] = 3
    assertEq(Gguf.deserialize(be3.asSlice()).unwrapErr().kind(), ErrorKind.UnsupportedEndianness)

    // Non-power-of-two alignment rejected on write
    assertEq(
        WriterBuilder.new().withAlignment(24).toBytes().unwrapErr().kind(),
        ErrorKind.InvalidAlignment,
    )

    // Forged huge metadata_kv_count rejected before allocation
    var forged = WriterBuilder.new().toBytes().unwrap()
    // bytes 16..24 = kvCount = 0x0000_0000_0000_FFFF (65535 > remaining)
    forged[16] = 0xFF
    forged[17] = 0xFF
    assertEq(Gguf.deserialize(forged.asSlice()).unwrapErr().kind(), ErrorKind.UnexpectedEof)

    // Invalid Bool byte (2) rejected
    var badBool = WriterBuilder.new().withBool("flag", true).toBytes().unwrap()
    // Find the bool byte right after key "flag" (24 + 8 + 4 + 4 = offset 40)
    badBool[40] = 2
    assertEq(Gguf.deserialize(badBool.asSlice()).unwrapErr().kind(), ErrorKind.InvalidBool)

    // Overlapping tensor spans rejected
    let dA = vec[1 as uint8; 32]
    let dB = vec[2 as uint8; 32]
    let tA = TensorView.new(GgmlType.F32, &[8], dA.asSlice()).unwrap()
    let tB = TensorView.new(GgmlType.F32, &[8], dB.asSlice()).unwrap()
    var b = WriterBuilder.new()
    b.addTensor("a", &tA).unwrap()
    b.addTensor("b", &tB).unwrap()
    var overlap = b.toBytes().unwrap()
    // Tensor "b"'s offset is at the end of tensor_infos right before dataStart padding:
    // Header=24, "a" entry = 8+1 + 4 + 8 + 4 + 8 = 33 -> pos 57
    // "b" entry = 8+1 + 4 + 8 + 4 + 8 = 33 -> offset bytes at 57+25..57+33 = 82..90
    assertEq(overlap[82], 32)
    overlap[82] = 0 // Force tensor "b" to overlap tensor "a" at offset 0!
    assertEq(Gguf.deserialize(overlap.asSlice()).unwrapErr().kind(), ErrorKind.OverlappingTensors)

    // Unaligned offset rejected
    overlap[82] = 4
    assertEq(Gguf.deserialize(overlap.asSlice()).unwrapErr().kind(), ErrorKind.UnalignedOffset)

    // Truncated tensor data rejected
    let valid = b.toBytes().unwrap()
    assertEq(
        Gguf.deserialize(&valid.asSlice()[..valid.len() - 1]).unwrapErr().kind(),
        ErrorKind.OffsetOutOfBounds,
    )
}

@test
func readerParityDiskLazyMmapCheckpoint() {
    let dir = env.tempDir().join(format("vertex-gguf-parity-{}", process.id()).asStr())
    fs.createDirAllBlocking(dir.asStr()).unwrap()
    let filePath = dir.join("model.gguf")

    let d1 = vec[0x5a as uint8; 64]
    let d2 = vec[0xa5 as uint8; 144]
    let t1 = TensorView.new(GgmlType.F32, &[16], d1.asSlice()).unwrap()
    let t2 = TensorView.new(GgmlType.Q4_K, &[256], d2.asSlice()).unwrap()

    var b = WriterBuilder.new()
        .withString("general.architecture", "llama")
        .withU32("llama.block_count", 2)
    b.addTensor("w1", &t1).unwrap()
    b.addTensor("w2", &t2).unwrap()
    b.writeToFileBlocking(filePath.asStr()).unwrap()

    // 1. Header-only disk reader
    let h = gguf.readFileHeaderBlocking(filePath.asStr()).unwrap()
    assertEq(h.len(), 2)
    assertEq(h.archU32("block_count").unwrap(), 2)

    // 2. LazyFile streaming reader (allocating + zero-alloc readTensorIntoBlocking)
    var lazy = LazyFile.openBlocking(filePath.asStr()).unwrap()
    assertEq(lazy.readTensorBlocking("w1").unwrap().asSlice(), d1.asSlice())
    assertEq(lazy.readTensorBlocking("w2").unwrap().asSlice(), d2.asSlice())
    var scratch = vec[0 as uint8; 144]
    lazy.readTensorIntoBlocking("w2", scratch.asMutSlice()).unwrap()
    assertEq(scratch.asSlice(), d2.asSlice())
    var shortBuf = vec[0 as uint8; 8]
    assertEq(
        lazy.readTensorIntoBlocking("w2", shortBuf.asMutSlice()).unwrapErr().kind(),
        ErrorKind.InvalidDimensions,
    )

    // 3. MmapFile & Checkpoint (when mmap feature enabled)
    checkMmapParity(filePath.asStr(), d1.asSlice(), d2.asSlice())

    let _ = fs.removeFileBlocking(filePath.asStr())
    let _ = fs.removeDirBlocking(dir.asStr())
}

@test
func ggufV2DuplicateInvalidUtf8AndAlignmentSpec() {
    // 1. Valid GGUF v2 file parses cleanly (wire layout identical to v3 LE)
    let payload = vec[0x77 as uint8; 16]
    let tv = TensorView.new(GgmlType.F32, &[4], payload.asSlice()).unwrap()
    var b = WriterBuilder.new().withString("general.architecture", "llama")
    b.addTensor("w", &tv).unwrap()
    var v2Bytes = b.toBytes().unwrap()
    v2Bytes[4] = 2 // version = 2
    let g2 = Gguf.deserialize(v2Bytes.asSlice()).unwrap()
    assertEq(g2.header().version(), 2)
    assertEq(g2.header().arch().unwrap(), "llama")
    assertEq(g2.tensor("w").unwrap().data(), payload.asSlice())

    // 2. Non-multiple-of-8 alignment rejected on read; multiple-of-8 (e.g. 24) accepted on read
    var alignBytes = WriterBuilder.new().withU32("general.alignment", 32).toBytes().unwrap()
    // Header=24, keyLen=8, "general.alignment"=17, valueType=4 => value at offset 53
    assertEq(alignBytes[53], 32)
    alignBytes[53] = 24
    let g24 = Gguf.deserialize(alignBytes.asSlice()).unwrap()
    assertEq(g24.header().alignment(), 24)
    alignBytes[53] = 12
    assertEq(Gguf.deserialize(alignBytes.asSlice()).unwrapErr().kind(), ErrorKind.InvalidAlignment)

    // 3. Invalid UTF-8 in metadata string value rejected
    var utf8Bytes = WriterBuilder.new().withString("k", "ab").toBytes().unwrap()
    // Header=24, keyLen=8, "k"=1, vtype=4, strLen=8 => string bytes at offset 45..47
    assertEq(utf8Bytes[45], 97) // 'a'
    utf8Bytes[45] = 0xFF
    assertEq(Gguf.deserialize(utf8Bytes.asSlice()).unwrapErr().kind(), ErrorKind.InvalidUtf8)

    // 4. Duplicate tensor name rejected on write and on read
    var dupBuilder = WriterBuilder.new()
    dupBuilder.addTensor("dup", &tv).unwrap()
    assertEq(dupBuilder.addTensor("dup", &tv).unwrapErr().kind(), ErrorKind.DuplicateTensor)

    // 5. Duplicate metadata key rejected on raw wire bytes
    // Manually craft header with 2 identical KV entries: key="k" (u8=1) twice
    var dupKv: Vec<uint8> = vec[
        0x47, 0x47, 0x55, 0x46, // GGUF
        3, 0, 0, 0,             // v3
        0, 0, 0, 0, 0, 0, 0, 0, // tensor_count = 0
        2, 0, 0, 0, 0, 0, 0, 0, // kv_count = 2
        1, 0, 0, 0, 0, 0, 0, 0, 107, 0, 0, 0, 0, 1, // "k" -> Uint8(1)
        1, 0, 0, 0, 0, 0, 0, 0, 107, 0, 0, 0, 0, 2, // "k" -> Uint8(2)
    ]
    assertEq(Gguf.deserialize(dupKv.asSlice()).unwrapErr().kind(), ErrorKind.DuplicateKey)
}

@cfg(feature = "mmap")
func checkMmapParity(filePath: &string, d1: &[uint8], d2: &[uint8]) {
    let mf = MmapFile.openBlocking(filePath).unwrap()
    assertEq(mf.tensor("w1").unwrap().data(), d1)
    assertEq(mf.tensor("w2").unwrap().data(), d2)

    let ckpt = Checkpoint.openBlocking(filePath).unwrap()
    assertEq(ckpt.shardCount(), 1)
    assertEq(ckpt.tensor("w1").unwrap().data(), d1)
    assertEq(ckpt.tensor("w2").unwrap().data(), d2)
}

@cfg(not(feature = "mmap"))
func checkMmapParity(_filePath: &string, _d1: &[uint8], _d2: &[uint8]) {}
