/// GGUF v3 single-file and split-file serializer (`WriterBuilder`, `SplitOptions`).
package gguf

import { HashMap } from "collections"
import { File, OpenOptions, createDirAllBlocking, removeFileBlocking, renameBlocking } from "fs"
import { BlockingWriter, BufWriter } from "io"
import { Path } from "path"
import "process"

/// Default maximum shard payload size (4 GiB) when writing split GGUF checkpoints.
public const DEFAULT_MAX_SHARD_SIZE: uint64 = 4 * 1024 * 1024 * 1024

/// Configuration for writing split GGUF shards (`<prefix>-00001-of-0000N.gguf`).
@derive(Clone, Copy, Debug)
public struct SplitOptions {
    maxShardSize: uint64
}

implement SplitOptions {
    public func new() -> SplitOptions {
        SplitOptions { maxShardSize: DEFAULT_MAX_SHARD_SIZE }
    }

    public func withMaxShardSize(self, bytes: uint64) -> SplitOptions {
        var o = self
        o.maxShardSize = bytes
        o
    }

    public func maxShardSize(&self) -> uint64 {
        self.maxShardSize
    }
}

internal struct PendingTensor<a> {
    name: string
    view: TensorView<a>
}

/// Builder for serializing valid GGUF v3 files (in memory, to any
/// `BlockingWriter`, atomically to a file, or split across shards).
public struct WriterBuilder<a> {
    alignment: uint32
    kvOrder: Vec<string>
    kvMap: HashMap<string, MetaValue>
    tensors: Vec<PendingTensor<a>>
    tensorNames: HashMap<string, bool>
}

implement<a> WriterBuilder<a> {
    public func new() -> WriterBuilder<a> {
        WriterBuilder {
            alignment: DEFAULT_ALIGNMENT,
            kvOrder: Vec.new(),
            kvMap: HashMap.new(),
            tensors: Vec.new(),
            tensorNames: HashMap.new(),
        }
    }

    /// Sets the tensor alignment in bytes (must be a power of two and >= 8).
    public func withAlignment(self, alignment: uint32) -> WriterBuilder<a> {
        var b = self
        b.alignment = alignment
        b
    }

    /// Sets or replaces a metadata key with an arbitrary `MetaValue`.
    public func withValue(self, key: &string, value: MetaValue) -> WriterBuilder<a> {
        var b = self
        b.setValue(key, value)
        b
    }

    public func setValue(&mut self, key: &string, value: MetaValue) {
        if !self.kvMap.containsKey(key) {
            self.kvOrder.push(String.from(key))
        }
        self.kvMap.insert(String.from(key), value)
    }

    public func withString(self, key: &string, value: &string) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.String(String.from(value)))
    }

    public func withBool(self, key: &string, value: bool) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Bool(value))
    }

    public func withU8(self, key: &string, value: uint8) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Uint8(value))
    }

    public func withI8(self, key: &string, value: int8) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Int8(value))
    }

    public func withU16(self, key: &string, value: uint16) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Uint16(value))
    }

    public func withI16(self, key: &string, value: int16) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Int16(value))
    }

    public func withU32(self, key: &string, value: uint32) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Uint32(value))
    }

    public func withI32(self, key: &string, value: int32) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Int32(value))
    }

    public func withU64(self, key: &string, value: uint64) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Uint64(value))
    }

    public func withI64(self, key: &string, value: int64) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Int64(value))
    }

    public func withF32(self, key: &string, value: float32) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Float32(value))
    }

    public func withF64(self, key: &string, value: float64) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Float64(value))
    }

    public func withArray(self, key: &string, arr: MetaArray) -> WriterBuilder<a> {
        self.withValue(key, MetaValue.Array(arr))
    }

    /// Registers a tensor to be written. Rejects empty or duplicate names.
    public func addTensor(&mut self, name: &string, view: &TensorView<a>) -> Result<()> {
        if name.isEmpty() {
            return Err(Error.new(ErrorKind.InvalidDimensions, String.from("tensor name cannot be empty")))
        }
        if self.tensorNames.containsKey(name) {
            return Err(Error.new(ErrorKind.DuplicateTensor, format("duplicate tensor `{name}`")))
        }
        self.tensorNames.insert(String.from(name), true)
        self.tensors.push(PendingTensor {
            name: String.from(name),
            view: view.clone(),
        })
        Ok(())
    }

    /// Serializes the GGUF v3 file into an in-memory `Vec<uint8>`.
    public func toBytes(&self) -> Result<Vec<uint8>> {
        var out: Vec<uint8> = Vec.new()
        let kvs = self.effectiveKvs()?
        writeGgufToVec(&kvs, self.tensors.asSlice(), self.alignment, &mut out)?
        Ok(out)
    }

    /// Streams the GGUF v3 file directly into any `BlockingWriter`.
    public func writeToWriterBlocking<W: BlockingWriter>(&self, writer: &mut W) -> Result<()> {
        let kvs = self.effectiveKvs()?
        writeGgufToWriter(&kvs, self.tensors.asSlice(), self.alignment, writer)
    }

    /// Atomically writes the GGUF v3 file to `path` (via temp file + rename).
    public func writeToFileBlocking(&self, path: &string) -> Result<()> {
        let kvs = self.effectiveKvs()?
        writeGgufFileAtomic(path, &kvs, self.tensors.asSlice(), self.alignment)
    }

    /// Splits the tensors across `<prefix>-00001-of-0000N.gguf` files in `dir`,
    /// writing full metadata + `split.*` keys to shard 0 and `split.*` keys to
    /// subsequent shards. Returns the paths of all written shard files.
    public func writeSplitToDirBlocking(
        &self,
        dir: &string,
        prefix: &string,
        opts: &SplitOptions,
    ) -> Result<Vec<string>> {
        if opts.maxShardSize == 0 {
            return Err(Error.new(
                ErrorKind.InvalidSplit,
                String.from("maxShardSize must be greater than zero"),
            ))
        }
        validateWriteAlignment(self.alignment)?
        match createDirAllBlocking(dir) {
            Ok(()) => {}
            Err(e) => return Err(Error.fromIo(e))
        }

        // Partition tensors into shards respecting maxShardSize (always >= 1 tensor per shard if non-empty).
        var groups: Vec<Vec<uint>> = Vec.new()
        var current: Vec<uint> = Vec.new()
        var currentBytes: uint64 = 0
        var i: uint = 0
        while i < self.tensors.len() {
            let tBytes = alignUp(self.tensors[i].view.nbytes() as uint64, self.alignment as uint64)?
            if !current.isEmpty() && currentBytes + tBytes > opts.maxShardSize {
                groups.push(current)
                current = Vec.new()
                currentBytes = 0
            }
            current.push(i)
            currentBytes += tBytes
            i += 1
        }
        if !current.isEmpty() || groups.isEmpty() {
            groups.push(current)
        }

        let shardCount = groups.len() as uint32
        let totalTensors = self.tensors.len() as int32
        let baseKvs = self.effectiveKvs()?

        var written: Vec<string> = Vec.withCapacity(groups.len())
        var s: uint = 0
        while s < groups.len() {
            var shardKvs: Vec<(string, MetaValue)> = Vec.new()
            if s == 0 {
                var ki: uint = 0
                while ki < baseKvs.len() {
                    let k = &baseKvs[ki].0
                    if k.asStr() != "split.no" && k.asStr() != "split.count" && k.asStr() != "split.tensors.count" {
                        shardKvs.push((k.clone(), baseKvs[ki].1.clone()))
                    }
                    ki += 1
                }
            } else if self.alignment != DEFAULT_ALIGNMENT {
                shardKvs.push((String.from("general.alignment"), MetaValue.Uint32(self.alignment)))
            }
            shardKvs.push((String.from("split.no"), MetaValue.Uint16(s as uint16)))
            shardKvs.push((String.from("split.count"), MetaValue.Uint16(shardCount as uint16)))
            shardKvs.push((String.from("split.tensors.count"), MetaValue.Int32(totalTensors)))

            let idxs = &groups[s]
            var shardTensors: Vec<PendingTensor<a>> = Vec.withCapacity(idxs.len())
            var ti: uint = 0
            while ti < idxs.len() {
                let src = &self.tensors[idxs[ti]]
                shardTensors.push(PendingTensor {
                    name: src.name.clone(),
                    view: src.view.clone(),
                })
                ti += 1
            }

            let fname = formatSplitFilename(prefix, (s as uint32) + 1, shardCount)
            let fullPath = Path.from(dir).join(fname.asStr()).intoString()
            writeGgufFileAtomic(fullPath.asStr(), &shardKvs, shardTensors.asSlice(), self.alignment)?
            written.push(fullPath)
            s += 1
        }
        Ok(written)
    }

    internal func effectiveKvs(&self) -> Result<Vec<(string, MetaValue)>> {
        validateWriteAlignment(self.alignment)?
        var out: Vec<(string, MetaValue)> = Vec.withCapacity(self.kvOrder.len() + 1)
        var hasAlign = false
        var i: uint = 0
        while i < self.kvOrder.len() {
            let k = &self.kvOrder[i]
            if k.isEmpty() || (k.len() as uint64) > MAX_KEY_BYTES {
                return Err(Error.new(ErrorKind.LimitExceeded, format("invalid metadata key `{k}`")))
            }
            let v = self.kvMap.get(k.asStr()).unwrap()
            match v {
                MetaValue.SkippedArray { elemType: _, len: _ } => {
                    return Err(Error.new(
                        ErrorKind.UnsupportedValueType,
                        format("cannot serialize SkippedArray for key `{k}`"),
                    ))
                }
                _ => {}
            }
            if k.asStr() == "general.alignment" {
                match *v {
                    MetaValue.Uint32(a) => {
                        if a != self.alignment {
                            return Err(Error.new(
                                ErrorKind.InvalidAlignment,
                                format("general.alignment={a} does not match builder alignment {}", self.alignment),
                            ))
                        }
                    }
                    _ => {
                        return Err(Error.new(
                            ErrorKind.InvalidAlignment,
                            String.from("general.alignment must be a uint32"),
                        ))
                    }
                }
                hasAlign = true
            }
            out.push((k.clone(), v.clone()))
            i += 1
        }
        if !hasAlign && self.alignment != DEFAULT_ALIGNMENT {
            out.push((String.from("general.alignment"), MetaValue.Uint32(self.alignment)))
        }
        Ok(out)
    }
}

internal func validateWriteAlignment(alignment: uint32) -> Result<()> {
    if alignment < 8 || (alignment & (alignment - 1)) != 0 {
        return Err(Error.new(
            ErrorKind.InvalidAlignment,
            format("write alignment {alignment} must be a power of two >= 8"),
        ))
    }
    Ok(())
}

internal func writeGgufFileAtomic<a>(
    path: &string,
    kvs: &[(string, MetaValue)],
    tensors: &[PendingTensor<a>],
    alignment: uint32,
) -> Result<()> {
    let pid = process.id()
    let tmpPath = format("{path}.tmp.{pid}")
    let file = match OpenOptions.new().write(true).create(true).truncate(true).openBlocking(tmpPath.asStr()) {
        Ok(f) => f
        Err(e) => return Err(Error.fromIo(e))
    }
    var buf = BufWriter.new(file)
    match writeGgufToWriter(kvs, tensors, alignment, &mut buf) {
        Ok(()) => {}
        Err(e) => {
            let _ = removeFileBlocking(tmpPath.asStr())
            return Err(e)
        }
    }
    match buf.flushBlocking() {
        Ok(()) => {}
        Err(e) => {
            let _ = removeFileBlocking(tmpPath.asStr())
            return Err(Error.fromIo(e))
        }
    }
    match renameBlocking(tmpPath.asStr(), path) {
        Ok(()) => Ok(())
        Err(e) => {
            let _ = removeFileBlocking(tmpPath.asStr())
            Err(Error.fromIo(e))
        }
    }
}

internal func encodeHeaderBytes<a>(
    kvs: &[(string, MetaValue)],
    tensors: &[PendingTensor<a>],
    alignment: uint32,
    out: &mut Vec<uint8>,
) -> Result<Vec<uint64>> {
    // Magic "GGUF"
    out.push(0x47)
    out.push(0x47)
    out.push(0x55)
    out.push(0x46)
    // Version 3
    pushU32(out, 3)
    // tensor_count, metadata_kv_count
    pushU64(out, tensors.len() as uint64)
    pushU64(out, kvs.len() as uint64)

    // Metadata KVs
    var ki: uint = 0
    while ki < kvs.len() {
        pushGgufString(out, kvs[ki].0.asStr())
        let val = &kvs[ki].1
        pushU32(out, val.valueType().toU32())
        pushMetaValue(out, val)?
        ki += 1
    }

    // Compute aligned relative tensor offsets
    var offsets: Vec<uint64> = Vec.withCapacity(tensors.len())
    var curOffset: uint64 = 0
    var ti: uint = 0
    while ti < tensors.len() {
        offsets.push(curOffset)
        let nextEnd = checkedAddU64(curOffset, tensors[ti].view.nbytes() as uint64)?
        curOffset = alignUp(nextEnd, alignment as uint64)?
        ti += 1
    }

    // Tensor info table
    var j: uint = 0
    while j < tensors.len() {
        let t = &tensors[j]
        pushGgufString(out, t.name.asStr())
        let dims = t.view.ggmlDims()
        pushU32(out, dims.len() as uint32)
        var d: uint = 0
        while d < dims.len() {
            pushU64(out, dims[d])
            d += 1
        }
        pushU32(out, t.view.ggmlType().toU32())
        pushU64(out, offsets[j])
        j += 1
    }

    // Zero padding to alignment boundary
    let headerEnd = out.len() as uint64
    let dataStart = alignUp(headerEnd, alignment as uint64)?
    var pad = dataStart - headerEnd
    while pad > 0 {
        out.push(0)
        pad -= 1
    }
    Ok(offsets)
}

internal func writeGgufToVec<a>(
    kvs: &[(string, MetaValue)],
    tensors: &[PendingTensor<a>],
    alignment: uint32,
    out: &mut Vec<uint8>,
) -> Result<()> {
    let offsets = encodeHeaderBytes(kvs, tensors, alignment, out)?
    let dataStart = out.len() as uint64
    var i: uint = 0
    while i < tensors.len() {
        let target = dataStart + offsets[i]
        while (out.len() as uint64) < target {
            out.push(0)
        }
        let bytes = tensors[i].view.data()
        var b: uint = 0
        while b < bytes.len() {
            out.push(bytes[b])
            b += 1
        }
        i += 1
    }
    Ok(())
}

internal func writeGgufToWriter<a, W: BlockingWriter>(
    kvs: &[(string, MetaValue)],
    tensors: &[PendingTensor<a>],
    alignment: uint32,
    writer: &mut W,
) -> Result<()> {
    var headerBytes: Vec<uint8> = Vec.new()
    let offsets = encodeHeaderBytes(kvs, tensors, alignment, &mut headerBytes)?
    writeAllBlocking(writer, headerBytes.asSlice())?

    let zeros: [uint8; 64] = [0; 64]
    var writtenData: uint64 = 0
    var i: uint = 0
    while i < tensors.len() {
        let target = offsets[i]
        var pad = target - writtenData
        while pad > 0 {
            let chunk: uint = if pad > 64 { 64 } else { pad as uint }
            writeAllBlocking(writer, &zeros[..chunk])?
            pad -= chunk as uint64
            writtenData += chunk as uint64
        }
        let data = tensors[i].view.data()
        writeAllBlocking(writer, data)?
        writtenData += data.len() as uint64
        i += 1
    }
    Ok(())
}

internal func writeAllBlocking<W: BlockingWriter>(writer: &mut W, bytes: &[uint8]) -> Result<()> {
    var offset: uint = 0
    while offset < bytes.len() {
        match writer.writeBlocking(&bytes[offset..]) {
            Ok(0) => {
                return Err(Error.new(ErrorKind.Io, String.from("write returned 0 bytes")))
            }
            Ok(n) => { offset += n }
            Err(e) => return Err(Error.fromIo(e))
        }
    }
    Ok(())
}

internal func pushBytes(out: &mut Vec<uint8>, src: &[uint8]) {
    var i: uint = 0
    while i < src.len() {
        out.push(src[i])
        i += 1
    }
}

internal func pushU16(out: &mut Vec<uint8>, v: uint16) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushI16(out: &mut Vec<uint8>, v: int16) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushU32(out: &mut Vec<uint8>, v: uint32) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushI32(out: &mut Vec<uint8>, v: int32) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushU64(out: &mut Vec<uint8>, v: uint64) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushI64(out: &mut Vec<uint8>, v: int64) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushF32(out: &mut Vec<uint8>, v: float32) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushF64(out: &mut Vec<uint8>, v: float64) {
    let b = v.toLeBytes()
    pushBytes(out, &b[..])
}

internal func pushGgufString(out: &mut Vec<uint8>, s: &string) {
    let b = s.asBytes()
    pushU64(out, b.len() as uint64)
    pushBytes(out, b)
}

internal func pushMetaArray(out: &mut Vec<uint8>, arr: &MetaArray) -> Result<()> {
    pushU32(out, arr.elemType().toU32())
    pushU64(out, arr.len() as uint64)
    match arr {
        MetaArray.Uint8(v) => pushBytes(out, v.asSlice())
        MetaArray.Int8(v) => {
            var i: uint = 0
            while i < v.len() { out.push(v[i] as uint8); i += 1 }
        }
        MetaArray.Uint16(v) => {
            var i: uint = 0
            while i < v.len() { pushU16(out, v[i]); i += 1 }
        }
        MetaArray.Int16(v) => {
            var i: uint = 0
            while i < v.len() { pushI16(out, v[i]); i += 1 }
        }
        MetaArray.Uint32(v) => {
            var i: uint = 0
            while i < v.len() { pushU32(out, v[i]); i += 1 }
        }
        MetaArray.Int32(v) => {
            var i: uint = 0
            while i < v.len() { pushI32(out, v[i]); i += 1 }
        }
        MetaArray.Float32(v) => {
            var i: uint = 0
            while i < v.len() { pushF32(out, v[i]); i += 1 }
        }
        MetaArray.Bool(v) => {
            var i: uint = 0
            while i < v.len() { out.push(if v[i] { 1 } else { 0 }); i += 1 }
        }
        MetaArray.String(v) => {
            var i: uint = 0
            while i < v.len() { pushGgufString(out, v[i].asStr()); i += 1 }
        }
        MetaArray.Uint64(v) => {
            var i: uint = 0
            while i < v.len() { pushU64(out, v[i]); i += 1 }
        }
        MetaArray.Int64(v) => {
            var i: uint = 0
            while i < v.len() { pushI64(out, v[i]); i += 1 }
        }
        MetaArray.Float64(v) => {
            var i: uint = 0
            while i < v.len() { pushF64(out, v[i]); i += 1 }
        }
        MetaArray.Nested(v) => {
            var i: uint = 0
            while i < v.len() { pushMetaArray(out, &v[i])?; i += 1 }
        }
    }
    Ok(())
}

internal func pushMetaValue(out: &mut Vec<uint8>, val: &MetaValue) -> Result<()> {
    match val {
        MetaValue.Uint8(v) => out.push(*v)
        MetaValue.Int8(v) => out.push(*v as uint8)
        MetaValue.Uint16(v) => pushU16(out, *v)
        MetaValue.Int16(v) => pushI16(out, *v)
        MetaValue.Uint32(v) => pushU32(out, *v)
        MetaValue.Int32(v) => pushI32(out, *v)
        MetaValue.Float32(v) => pushF32(out, *v)
        MetaValue.Bool(v) => out.push(if *v { 1 } else { 0 })
        MetaValue.String(s) => pushGgufString(out, s.asStr())
        MetaValue.Array(a) => pushMetaArray(out, a)?
        MetaValue.Uint64(v) => pushU64(out, *v)
        MetaValue.Int64(v) => pushI64(out, *v)
        MetaValue.Float64(v) => pushF64(out, *v)
        MetaValue.SkippedArray { elemType: _, len: _ } => {
            return Err(Error.new(ErrorKind.UnsupportedValueType, String.from("cannot serialize SkippedArray")))
        }
    }
    Ok(())
}
