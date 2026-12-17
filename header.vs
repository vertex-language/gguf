/// GGUF v2/v3 header parser, validator, `Header`, `TensorInfo`, and `ParseOptions`.
package gguf

import { HashMap } from "collections"
import { BlockingReader } from "io"
import "str"

/// Default tensor data alignment in bytes when `general.alignment` is omitted.
public const DEFAULT_ALIGNMENT: uint32 = 32

/// Maximum metadata key length per GGUF spec (`2^16 - 1`).
public const MAX_KEY_BYTES: uint64 = 65535

/// Configurable defensive limits and fast-path options for GGUF header parsing.
@derive(Clone, Copy, Debug, PartialEq, Eq)
public struct ParseOptions {
    maxMetadataKv: uint64
    maxTensorCount: uint64
    maxStringBytes: uint64
    maxArrayLen: uint64
    maxArrayDepth: uint
    skipArraysOver: Option<uint64>
}

implement ParseOptions {
    /// Returns default safety limits with full metadata array loading.
    public func new() -> ParseOptions {
        ParseOptions {
            maxMetadataKv: 65536,
            maxTensorCount: 1000000,
            maxStringBytes: 64 * 1024 * 1024,
            maxArrayLen: 16777216,
            maxArrayDepth: 16,
            skipArraysOver: None,
        }
    }

    public func withMaxMetadataKv(self, limit: uint64) -> ParseOptions {
        var o = self
        o.maxMetadataKv = limit
        o
    }

    public func withMaxTensorCount(self, limit: uint64) -> ParseOptions {
        var o = self
        o.maxTensorCount = limit
        o
    }

    public func withMaxStringBytes(self, limit: uint64) -> ParseOptions {
        var o = self
        o.maxStringBytes = limit
        o
    }

    public func withMaxArrayLen(self, limit: uint64) -> ParseOptions {
        var o = self
        o.maxArrayLen = limit
        o
    }

    public func withMaxArrayDepth(self, limit: uint) -> ParseOptions {
        var o = self
        o.maxArrayDepth = limit
        o
    }

    /// Skips allocating arrays with more than `threshold` elements, recording
    /// `MetaValue.SkippedArray { elemType, len }` while still validating bounds.
    public func withSkipArraysOver(self, threshold: uint64) -> ParseOptions {
        var o = self
        o.skipArraysOver = Some(threshold)
        o
    }

    /// Convenience toggle: when `true`, skips allocating arrays over 1024 elements.
    public func withSkipLargeArrays(self, skip: bool) -> ParseOptions {
        var o = self
        if skip {
            o.skipArraysOver = Some(1024)
        } else {
            o.skipArraysOver = None
        }
        o
    }
}

/// Validated tensor directory entry from a GGUF header.
@derive(Clone, Debug, PartialEq, Eq)
public struct TensorInfo {
    name: string
    ggmlType: GgmlType
    ggmlDims: Vec<uint64>
    offset: uint64
    nbytes: uint64
}

implement TensorInfo {
    public func name(&self) -> &string { self.name.asStr() }
    public func ggmlType(&self) -> GgmlType { self.ggmlType }
    /// Raw GGML innermost-first dimensions `[ne0, ne1, ...]`.
    public func ggmlDims(&self) -> &[uint64] { self.ggmlDims.asSlice() }
    /// Row-major shape `[..., ne1, ne0]` matching `safetensors` and `tensor`.
    public func shape(&self) -> Vec<uint> { reverseDimsToShape(self.ggmlDims.asSlice()) }
    /// Byte offset relative to `header.dataStart()`.
    public func offset(&self) -> uint64 { self.offset }
    /// Exact byte size of this tensor's payload.
    public func nbytes(&self) -> uint64 { self.nbytes }
}

/// Parsed and validated GGUF header (metadata KV pairs + tensor directory).
@derive(Clone, Debug)
public struct Header {
    version: uint32
    alignment: uint32
    dataStart: uint64
    kvKeys: Vec<string>
    metadata: HashMap<string, MetaValue>
    tensorOrder: Vec<string>
    tensors: HashMap<string, TensorInfo>
}

implement Header {
    public func version(&self) -> uint32 { self.version }
    public func alignment(&self) -> uint32 { self.alignment }
    /// Absolute byte offset in the file where the aligned tensor data section starts.
    public func dataStart(&self) -> uint64 { self.dataStart }

    /// Metadata keys in the exact order they appeared in the file.
    public func keys(&self) -> &[string] { self.kvKeys.asSlice() }

    /// Full metadata map.
    public func metadata(&self) -> &HashMap<string, MetaValue> { &self.metadata }

    /// Raw metadata value lookup.
    public func get(&self, key: &string) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    public func getString(&self, key: &string) -> Option<&string> {
        match self.metadata.get(key) {
            Some(v) => v.asString()
            None => None
        }
    }

    public func getBool(&self, key: &string) -> Option<bool> {
        match self.metadata.get(key) {
            Some(v) => v.asBool()
            None => None
        }
    }

    public func getU32(&self, key: &string) -> Option<uint32> {
        match self.metadata.get(key) {
            Some(v) => v.asU32()
            None => None
        }
    }

    /// Widening unsigned integer getter (`Uint8`/`Uint16`/`Uint32`/`Uint64`).
    public func getU64(&self, key: &string) -> Option<uint64> {
        match self.metadata.get(key) {
            Some(v) => v.asU64()
            None => None
        }
    }

    /// Alias for `getU64`, widening across unsigned integer metadata types.
    public func getUInt(&self, key: &string) -> Option<uint64> {
        self.getU64(key)
    }

    public func getI32(&self, key: &string) -> Option<int32> {
        match self.metadata.get(key) {
            Some(v) => v.asI32()
            None => None
        }
    }

    public func getI64(&self, key: &string) -> Option<int64> {
        match self.metadata.get(key) {
            Some(v) => v.asI64()
            None => None
        }
    }

    public func getF32(&self, key: &string) -> Option<float32> {
        match self.metadata.get(key) {
            Some(v) => v.asF32()
            None => None
        }
    }

    public func getF64(&self, key: &string) -> Option<float64> {
        match self.metadata.get(key) {
            Some(v) => v.asF64()
            None => None
        }
    }

    public func getStringArray(&self, key: &string) -> Option<&[string]> {
        match self.metadata.get(key) {
            Some(v) => v.asStringArray()
            None => None
        }
    }

    public func getF32Array(&self, key: &string) -> Option<&[float32]> {
        match self.metadata.get(key) {
            Some(v) => v.asF32Array()
            None => None
        }
    }

    public func getI32Array(&self, key: &string) -> Option<&[int32]> {
        match self.metadata.get(key) {
            Some(v) => v.asI32Array()
            None => None
        }
    }

    public func getU32Array(&self, key: &string) -> Option<&[uint32]> {
        match self.metadata.get(key) {
            Some(v) => v.asU32Array()
            None => None
        }
    }

    /// Value of `general.architecture` (e.g. `"llama"`, `"qwen3"`, `"gemma3"`).
    public func arch(&self) -> Option<&string> {
        self.getString("general.architecture")
    }

    /// Looks up `"{arch}.{suffix}"` as a string.
    public func archString(&self, suffix: &string) -> Option<&string> {
        let a = match self.arch() {
            Some(v) => v
            None => return None
        }
        let full = format("{a}.{suffix}")
        self.getString(full.asStr())
    }

    /// Looks up `"{arch}.{suffix}"` as a `uint32`.
    public func archU32(&self, suffix: &string) -> Option<uint32> {
        let a = match self.arch() {
            Some(v) => v
            None => return None
        }
        let full = format("{a}.{suffix}")
        self.getU32(full.asStr())
    }

    /// Looks up `"{arch}.{suffix}"` as a widened `uint64`.
    public func archU64(&self, suffix: &string) -> Option<uint64> {
        let a = match self.arch() {
            Some(v) => v
            None => return None
        }
        let full = format("{a}.{suffix}")
        self.getU64(full.asStr())
    }

    /// Looks up `"{arch}.{suffix}"` as a `float32`.
    public func archF32(&self, suffix: &string) -> Option<float32> {
        let a = match self.arch() {
            Some(v) => v
            None => return None
        }
        let full = format("{a}.{suffix}")
        self.getF32(full.asStr())
    }

    /// Tensor metadata lookup by name.
    public func info(&self, name: &string) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Tensor names in the order they appeared in the tensor directory.
    public func names(&self) -> &[string] {
        self.tensorOrder.asSlice()
    }

    public func contains(&self, name: &string) -> bool {
        self.tensors.containsKey(name)
    }

    /// Number of tensors in this GGUF file.
    public func len(&self) -> uint {
        self.tensorOrder.len()
    }

    public func isEmpty(&self) -> bool {
        self.tensorOrder.isEmpty()
    }
}

/// Aligns `offset` upward to the next multiple of `alignment` (which must be > 0).
public func alignUp(offset: uint64, alignment: uint64) -> Result<uint64> {
    if alignment == 0 {
        return Err(Error.new(ErrorKind.InvalidAlignment, String.from("alignment cannot be zero")))
    }
    let rem = offset % alignment
    if rem == 0 {
        return Ok(offset)
    }
    checkedAddU64(offset, alignment - rem)
}

internal trait ByteSource {
    func readExact(&mut self, dst: &mut [uint8]) -> Result<()>
    func skipBytes(&mut self, n: uint64) -> Result<()>
    func pos(&self) -> uint64
    func remaining(&self) -> uint64
    func totalLen(&self) -> uint64
}

internal struct SliceSource<a> {
    bytes: &a [uint8]
    offset: uint
}

implement<a> SliceSource<a> {
    internal func new(bytes: &a [uint8]) -> SliceSource<a> {
        SliceSource { bytes, offset: 0 }
    }
}

implement<a> ByteSource for SliceSource<a> {
    func readExact(&mut self, dst: &mut [uint8]) -> Result<()> {
        let need = dst.len()
        if need > self.bytes.len() - self.offset {
            return Err(Error.new(
                ErrorKind.UnexpectedEof,
                format(
                    "unexpected EOF at byte {}: needed {need} bytes, only {} remaining",
                    self.offset,
                    self.bytes.len() - self.offset,
                ),
            ))
        }
        var i: uint = 0
        while i < need {
            dst[i] = self.bytes[self.offset + i]
            i += 1
        }
        self.offset += need
        Ok(())
    }

    func skipBytes(&mut self, n: uint64) -> Result<()> {
        let rem = (self.bytes.len() - self.offset) as uint64
        if n > rem {
            return Err(Error.new(
                ErrorKind.UnexpectedEof,
                format("unexpected EOF skipping {n} bytes at offset {} ({rem} remaining)", self.offset),
            ))
        }
        self.offset += n as uint
        Ok(())
    }

    func pos(&self) -> uint64 { self.offset as uint64 }
    func remaining(&self) -> uint64 { (self.bytes.len() - self.offset) as uint64 }
    func totalLen(&self) -> uint64 { self.bytes.len() as uint64 }
}

internal struct ReaderSource<R> {
    reader: R
    offset: uint64
    total: uint64
}

implement<R: BlockingReader> ReaderSource<R> {
    internal func new(reader: R, total: uint64) -> ReaderSource<R> {
        ReaderSource { reader, offset: 0, total }
    }
}

implement<R: BlockingReader> ByteSource for ReaderSource<R> {
    func readExact(&mut self, dst: &mut [uint8]) -> Result<()> {
        let need = dst.len() as uint64
        if need > self.total - self.offset {
            return Err(Error.new(
                ErrorKind.UnexpectedEof,
                format(
                    "unexpected EOF at byte {}: needed {need} bytes, only {} remaining",
                    self.offset,
                    self.total - self.offset,
                ),
            ))
        }
        var filled: uint = 0
        while filled < dst.len() {
            match self.reader.readBlocking(&mut dst[filled..]) {
                Ok(0) => {
                    return Err(Error.new(
                        ErrorKind.UnexpectedEof,
                        format("unexpected EOF after reading {filled} of {} bytes", dst.len()),
                    ))
                }
                Ok(n) => {
                    filled += n
                    self.offset += n as uint64
                }
                Err(e) => return Err(Error.fromIo(e))
            }
        }
        Ok(())
    }

    func skipBytes(&mut self, n: uint64) -> Result<()> {
        let rem = self.total - self.offset
        if n > rem {
            return Err(Error.new(
                ErrorKind.UnexpectedEof,
                format("unexpected EOF skipping {n} bytes at offset {} ({rem} remaining)", self.offset),
            ))
        }
        var left = n
        var scratch: [uint8; 4096] = [0; 4096]
        while left > 0 {
            let chunk: uint = if left > 4096 { 4096 } else { left as uint }
            self.readExact(&mut scratch[..chunk])?
            left -= chunk as uint64
        }
        Ok(())
    }

    func pos(&self) -> uint64 { self.offset }
    func remaining(&self) -> uint64 { self.total - self.offset }
    func totalLen(&self) -> uint64 { self.total }
}

internal func readU8<S: ByteSource>(src: &mut S) -> Result<uint8> {
    var b: [uint8; 1] = [0; 1]
    src.readExact(&mut b[..])?
    Ok(b[0])
}

internal func readI8<S: ByteSource>(src: &mut S) -> Result<int8> {
    var b: [uint8; 1] = [0; 1]
    src.readExact(&mut b[..])?
    Ok(int8.fromLeBytes(b))
}

internal func readU16<S: ByteSource>(src: &mut S) -> Result<uint16> {
    var b: [uint8; 2] = [0; 2]
    src.readExact(&mut b[..])?
    Ok(uint16.fromLeBytes(b))
}

internal func readI16<S: ByteSource>(src: &mut S) -> Result<int16> {
    var b: [uint8; 2] = [0; 2]
    src.readExact(&mut b[..])?
    Ok(int16.fromLeBytes(b))
}

internal func readU32<S: ByteSource>(src: &mut S) -> Result<uint32> {
    var b: [uint8; 4] = [0; 4]
    src.readExact(&mut b[..])?
    Ok(uint32.fromLeBytes(b))
}

internal func readI32<S: ByteSource>(src: &mut S) -> Result<int32> {
    var b: [uint8; 4] = [0; 4]
    src.readExact(&mut b[..])?
    Ok(int32.fromLeBytes(b))
}

internal func readU64<S: ByteSource>(src: &mut S) -> Result<uint64> {
    var b: [uint8; 8] = [0; 8]
    src.readExact(&mut b[..])?
    Ok(uint64.fromLeBytes(b))
}

internal func readI64<S: ByteSource>(src: &mut S) -> Result<int64> {
    var b: [uint8; 8] = [0; 8]
    src.readExact(&mut b[..])?
    Ok(int64.fromLeBytes(b))
}

internal func readF32<S: ByteSource>(src: &mut S) -> Result<float32> {
    var b: [uint8; 4] = [0; 4]
    src.readExact(&mut b[..])?
    Ok(float32.fromLeBytes(b))
}

internal func readF64<S: ByteSource>(src: &mut S) -> Result<float64> {
    var b: [uint8; 8] = [0; 8]
    src.readExact(&mut b[..])?
    Ok(float64.fromLeBytes(b))
}

internal func readBool<S: ByteSource>(src: &mut S) -> Result<bool> {
    let v = readU8(src)?
    if v == 0 {
        Ok(false)
    } else if v == 1 {
        Ok(true)
    } else {
        Err(Error.new(ErrorKind.InvalidBool, format("invalid GGUF bool byte {v} (expected 0 or 1)")))
    }
}

internal func readGgufString<S: ByteSource>(src: &mut S, maxLen: uint64) -> Result<string> {
    let len = readU64(src)?
    if len > maxLen {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("string length {len} exceeds limit {maxLen}"),
        ))
    }
    if len > src.remaining() {
        return Err(Error.new(
            ErrorKind.UnexpectedEof,
            format("string length {len} exceeds remaining {} bytes", src.remaining()),
        ))
    }
    var buf = vec[0 as uint8; len as uint]
    if len > 0 {
        src.readExact(buf.asMutSlice())?
    }
    match String.fromUtf8(buf) {
        Ok(s) => Ok(s)
        Err(_) => Err(Error.new(ErrorKind.InvalidUtf8, String.from("invalid UTF-8 in GGUF string")))
    }
}

internal func skipArrayElements<S: ByteSource>(
    src: &mut S,
    elemType: ValueType,
    len: uint64,
    opts: &ParseOptions,
    depth: uint,
) -> Result<()> {
    if depth > opts.maxArrayDepth {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("array nesting depth exceeds limit {}", opts.maxArrayDepth),
        ))
    }
    if len > opts.maxArrayLen {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("array length {len} exceeds limit {}", opts.maxArrayLen),
        ))
    }
    let minBytes = checkedMulU64(len, elemType.minEncodedBytes())?
    if minBytes > src.remaining() {
        return Err(Error.new(
            ErrorKind.UnexpectedEof,
            format("array of {len} elements needs at least {minBytes} bytes, only {} remaining", src.remaining()),
        ))
    }
    match elemType.scalarSize() {
        Some(sz) => {
            if elemType == ValueType.Bool {
                var i: uint64 = 0
                while i < len {
                    let _ = readBool(src)?
                    i += 1
                }
                return Ok(())
            }
            let total = checkedMulU64(len, sz)?
            src.skipBytes(total)
        }
        None => match elemType {
            ValueType.String => {
                var i: uint64 = 0
                while i < len {
                    let slen = readU64(src)?
                    if slen > opts.maxStringBytes {
                        return Err(Error.new(
                            ErrorKind.LimitExceeded,
                            format("string length {slen} exceeds limit {}", opts.maxStringBytes),
                        ))
                    }
                    src.skipBytes(slen)?
                    i += 1
                }
                Ok(())
            }
            ValueType.Array => {
                var i: uint64 = 0
                while i < len {
                    let innerType = ValueType.fromU32(readU32(src)?)?
                    let innerLen = readU64(src)?
                    skipArrayElements(src, innerType, innerLen, opts, depth + 1)?
                    i += 1
                }
                Ok(())
            }
            _ => Ok(())
        }
    }
}

internal func readArray<S: ByteSource>(
    src: &mut S,
    elemType: ValueType,
    len: uint64,
    opts: &ParseOptions,
    depth: uint,
) -> Result<MetaArray> {
    if depth > opts.maxArrayDepth {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("array nesting depth exceeds limit {}", opts.maxArrayDepth),
        ))
    }
    if len > opts.maxArrayLen {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("array length {len} exceeds limit {}", opts.maxArrayLen),
        ))
    }
    let minBytes = checkedMulU64(len, elemType.minEncodedBytes())?
    if minBytes > src.remaining() {
        return Err(Error.new(
            ErrorKind.UnexpectedEof,
            format("array of {len} elements needs at least {minBytes} bytes, only {} remaining", src.remaining()),
        ))
    }
    let count = len as uint
    match elemType {
        ValueType.Uint8 => {
            var v = vec[0 as uint8; count]
            if count > 0 { src.readExact(v.asMutSlice())? }
            Ok(MetaArray.Uint8(v))
        }
        ValueType.Int8 => {
            var v: Vec<int8> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readI8(src)?); i += 1 }
            Ok(MetaArray.Int8(v))
        }
        ValueType.Uint16 => {
            var v: Vec<uint16> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readU16(src)?); i += 1 }
            Ok(MetaArray.Uint16(v))
        }
        ValueType.Int16 => {
            var v: Vec<int16> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readI16(src)?); i += 1 }
            Ok(MetaArray.Int16(v))
        }
        ValueType.Uint32 => {
            var v: Vec<uint32> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readU32(src)?); i += 1 }
            Ok(MetaArray.Uint32(v))
        }
        ValueType.Int32 => {
            var v: Vec<int32> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readI32(src)?); i += 1 }
            Ok(MetaArray.Int32(v))
        }
        ValueType.Float32 => {
            var v: Vec<float32> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readF32(src)?); i += 1 }
            Ok(MetaArray.Float32(v))
        }
        ValueType.Bool => {
            var v: Vec<bool> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readBool(src)?); i += 1 }
            Ok(MetaArray.Bool(v))
        }
        ValueType.String => {
            var v: Vec<string> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readGgufString(src, opts.maxStringBytes)?); i += 1 }
            Ok(MetaArray.String(v))
        }
        ValueType.Uint64 => {
            var v: Vec<uint64> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readU64(src)?); i += 1 }
            Ok(MetaArray.Uint64(v))
        }
        ValueType.Int64 => {
            var v: Vec<int64> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readI64(src)?); i += 1 }
            Ok(MetaArray.Int64(v))
        }
        ValueType.Float64 => {
            var v: Vec<float64> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count { v.push(readF64(src)?); i += 1 }
            Ok(MetaArray.Float64(v))
        }
        ValueType.Array => {
            var v: Vec<MetaArray> = Vec.withCapacity(count)
            var i: uint = 0
            while i < count {
                let innerType = ValueType.fromU32(readU32(src)?)?
                let innerLen = readU64(src)?
                v.push(readArray(src, innerType, innerLen, opts, depth + 1)?)
                i += 1
            }
            Ok(MetaArray.Nested(v))
        }
    }
}

internal func readMetaValue<S: ByteSource>(
    src: &mut S,
    vtype: ValueType,
    opts: &ParseOptions,
) -> Result<MetaValue> {
    match vtype {
        ValueType.Uint8 => Ok(MetaValue.Uint8(readU8(src)?))
        ValueType.Int8 => Ok(MetaValue.Int8(readI8(src)?))
        ValueType.Uint16 => Ok(MetaValue.Uint16(readU16(src)?))
        ValueType.Int16 => Ok(MetaValue.Int16(readI16(src)?))
        ValueType.Uint32 => Ok(MetaValue.Uint32(readU32(src)?))
        ValueType.Int32 => Ok(MetaValue.Int32(readI32(src)?))
        ValueType.Float32 => Ok(MetaValue.Float32(readF32(src)?))
        ValueType.Bool => Ok(MetaValue.Bool(readBool(src)?))
        ValueType.String => Ok(MetaValue.String(readGgufString(src, opts.maxStringBytes)?))
        ValueType.Uint64 => Ok(MetaValue.Uint64(readU64(src)?))
        ValueType.Int64 => Ok(MetaValue.Int64(readI64(src)?))
        ValueType.Float64 => Ok(MetaValue.Float64(readF64(src)?))
        ValueType.Array => {
            let elemType = ValueType.fromU32(readU32(src)?)?
            let len = readU64(src)?
            if let Some(threshold) = opts.skipArraysOver {
                if len > threshold {
                    skipArrayElements(src, elemType, len, opts, 1)?
                    return Ok(MetaValue.SkippedArray { elemType, len })
                }
            }
            let arr = readArray(src, elemType, len, opts, 1)?
            Ok(MetaValue.Array(arr))
        }
    }
}

internal func parseHeaderFromSource<S: ByteSource>(src: &mut S, opts: &ParseOptions) -> Result<Header> {
    // 1. Magic ("GGUF")
    var magic: [uint8; 4] = [0; 4]
    src.readExact(&mut magic[..])?
    if magic[0] != 0x47 || magic[1] != 0x47 || magic[2] != 0x55 || magic[3] != 0x46 {
        return Err(Error.new(
            ErrorKind.InvalidMagic,
            format(
                "invalid GGUF magic [{:02x}, {:02x}, {:02x}, {:02x}] (expected \"GGUF\")",
                magic[0],
                magic[1],
                magic[2],
                magic[3],
            ),
        ))
    }

    // 2. Version & endianness check
    let version = readU32(src)?
    if (version & 0x0000FFFF) == 0 && version != 0 {
        return Err(Error.new(
            ErrorKind.UnsupportedEndianness,
            format("unsupported big-endian GGUF file (raw version 0x{version:08x})"),
        ))
    }
    if version != 2 && version != 3 {
        return Err(Error.new(
            ErrorKind.UnsupportedVersion,
            format("unsupported GGUF version {version} (supported: 2, 3)"),
        ))
    }

    // 3. Counts
    let tensorCount = readU64(src)?
    let kvCount = readU64(src)?
    if kvCount > opts.maxMetadataKv {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("metadata KV count {kvCount} exceeds limit {}", opts.maxMetadataKv),
        ))
    }
    if tensorCount > opts.maxTensorCount {
        return Err(Error.new(
            ErrorKind.LimitExceeded,
            format("tensor count {tensorCount} exceeds limit {}", opts.maxTensorCount),
        ))
    }
    // Minimum bytes per KV is 13 (8 key len + 4 type + >=1 val); per tensor is 24.
    let minKvBytes = checkedMulU64(kvCount, 12)?
    let minTensorBytes = checkedMulU64(tensorCount, 24)?
    let minNeeded = checkedAddU64(minKvBytes, minTensorBytes)?
    if minNeeded > src.remaining() {
        return Err(Error.new(
            ErrorKind.UnexpectedEof,
            format("header counts require at least {minNeeded} bytes, only {} remaining", src.remaining()),
        ))
    }

    // 4. Metadata KVs
    var kvKeys: Vec<string> = Vec.withCapacity(kvCount as uint)
    var metadata: HashMap<string, MetaValue> = HashMap.new()
    var ki: uint64 = 0
    while ki < kvCount {
        let key = readGgufString(src, MAX_KEY_BYTES)?
        if key.isEmpty() {
            return Err(Error.new(ErrorKind.InvalidUtf8, String.from("metadata key cannot be empty")))
        }
        if metadata.containsKey(key.asStr()) {
            return Err(Error.new(ErrorKind.DuplicateKey, format("duplicate metadata key `{key}`")))
        }
        let vtype = ValueType.fromU32(readU32(src)?)?
        let val = readMetaValue(src, vtype, opts)?
        kvKeys.push(key.clone())
        metadata.insert(key, val)
        ki += 1
    }

    // 5. Alignment
    var alignment: uint32 = DEFAULT_ALIGNMENT
    if let Some(av) = metadata.get("general.alignment") {
        match *av {
            MetaValue.Uint32(a) => {
                if a == 0 || (a % 8) != 0 {
                    return Err(Error.new(
                        ErrorKind.InvalidAlignment,
                        format("invalid general.alignment {a} (must be non-zero multiple of 8)"),
                    ))
                }
                alignment = a
            }
            _ => {
                return Err(Error.new(
                    ErrorKind.InvalidAlignment,
                    String.from("general.alignment must be a uint32"),
                ))
            }
        }
    }

    // 6. Tensor info directory
    var tensorOrder: Vec<string> = Vec.withCapacity(tensorCount as uint)
    var tensors: HashMap<string, TensorInfo> = HashMap.new()
    var spans: Vec<(uint64, uint64)> = Vec.withCapacity(tensorCount as uint)

    var ti: uint64 = 0
    while ti < tensorCount {
        let name = readGgufString(src, opts.maxStringBytes)?
        if name.isEmpty() {
            return Err(Error.new(ErrorKind.InvalidDimensions, String.from("tensor name cannot be empty")))
        }
        if tensors.containsKey(name.asStr()) {
            return Err(Error.new(ErrorKind.DuplicateTensor, format("duplicate tensor `{name}`")))
        }
        let nDims = readU32(src)?
        if (nDims as uint) > MAX_DIMS {
            return Err(Error.new(
                ErrorKind.InvalidDimensions,
                format("tensor `{name}` has {nDims} dimensions (maximum is {MAX_DIMS})"),
            ))
        }
        var dims: Vec<uint64> = Vec.withCapacity(nDims as uint)
        var d: uint32 = 0
        while d < nDims {
            let dim = readU64(src)?
            if dim > MAX_DIM_SIZE {
                return Err(Error.new(
                    ErrorKind.InvalidDimensions,
                    format("tensor `{name}` dimension {dim} exceeds int64.MAX"),
                ))
            }
            dims.push(dim)
            d += 1
        }
        let ggmlType = GgmlType.fromU32(readU32(src)?)?
        let offset = readU64(src)?
        if offset % (alignment as uint64) != 0 {
            return Err(Error.new(
                ErrorKind.UnalignedOffset,
                format("tensor `{name}` offset {offset} is not aligned to {alignment} bytes"),
            ))
        }
        let nbytes = ggmlType.nbytes(dims.asSlice())?
        let end = checkedAddU64(offset, nbytes)?
        spans.push((offset, end))

        let info = TensorInfo {
            name: name.clone(),
            ggmlType,
            ggmlDims: dims,
            offset,
            nbytes,
        }
        tensorOrder.push(name.clone())
        tensors.insert(name, info)
        ti += 1
    }

    // 7. Data start alignment & bounds check
    let headerEnd = src.pos()
    let alignedStart = alignUp(headerEnd, alignment as uint64)?
    let total = src.totalLen()
    let dataStart = if tensorCount == 0 && alignedStart > total {
        headerEnd
    } else {
        if alignedStart > total {
            return Err(Error.new(
                ErrorKind.OffsetOutOfBounds,
                format("aligned tensor data start {alignedStart} exceeds file size {total}"),
            ))
        }
        alignedStart
    }

    let dataLen = total - dataStart
    var si: uint = 0
    while si < spans.len() {
        let (_, end) = spans[si]
        if end > dataLen {
            return Err(Error.new(
                ErrorKind.OffsetOutOfBounds,
                format("tensor end offset {end} exceeds tensor data section size {dataLen}"),
            ))
        }
        si += 1
    }

    // 8. Check no two non-empty tensor spans overlap
    validateNoOverlaps(&mut spans)?

    Ok(Header {
        version,
        alignment,
        dataStart,
        kvKeys,
        metadata,
        tensorOrder,
        tensors,
    })
}

internal func validateNoOverlaps(spans: &mut Vec<(uint64, uint64)>) -> Result<()> {
    if spans.len() <= 1 {
        return Ok(())
    }
    // Sort by start offset ascending via simple heapsort/quicksort (O(n log n)).
    sortSpans(spans.asMutSlice())
    var prevEnd: uint64 = 0
    var hasPrev = false
    var i: uint = 0
    while i < spans.len() {
        let (s, e) = spans[i]
        if e > s {
            if hasPrev && s < prevEnd {
                return Err(Error.new(
                    ErrorKind.OverlappingTensors,
                    format("overlapping tensor byte ranges: previous ends at {prevEnd}, next starts at {s}"),
                ))
            }
            prevEnd = e
            hasPrev = true
        }
        i += 1
    }
    Ok(())
}

internal func sortSpans(arr: &mut [(uint64, uint64)]) {
    let n = arr.len()
    if n <= 1 {
        return
    }
    // Heapsort: O(n log n) worst-case, zero recursion stack risk.
    var start = n / 2
    while start > 0 {
        start -= 1
        siftDown(arr, start, n)
    }
    var end = n
    while end > 1 {
        end -= 1
        let tmp = arr[0]
        arr[0] = arr[end]
        arr[end] = tmp
        siftDown(arr, 0, end)
    }
}

internal func siftDown(arr: &mut [(uint64, uint64)], rootStart: uint, len: uint) {
    var root = rootStart
    loop {
        let left = 2 * root + 1
        if left >= len {
            break
        }
        var largest = root
        if spanLess(arr[largest], arr[left]) {
            largest = left
        }
        let right = left + 1
        if right < len && spanLess(arr[largest], arr[right]) {
            largest = right
        }
        if largest == root {
            break
        }
        let tmp = arr[root]
        arr[root] = arr[largest]
        arr[largest] = tmp
        root = largest
    }
}

internal func spanLess(a: (uint64, uint64), b: (uint64, uint64)) -> bool {
    if a.0 != b.0 {
        return a.0 < b.0
    }
    a.1 < b.1
}
