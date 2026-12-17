/// Zero-copy buffer reader (`Gguf<a>`) and header-only file helpers.
package gguf

import { File } from "fs"
import { BufReader } from "io"

/// Parses and validates only the GGUF header from an in-memory byte slice.
public func readHeader(bytes: &[uint8]) -> Result<Header> {
    let opts = ParseOptions.new()
    readHeaderWith(bytes, &opts)
}

/// Parses and validates only the GGUF header from `bytes` using custom `ParseOptions`.
public func readHeaderWith(bytes: &[uint8], opts: &ParseOptions) -> Result<Header> {
    var src = SliceSource.new(bytes)
    parseHeaderFromSource(&mut src, opts)
}

/// Reads and validates only the header of a `.gguf` file on disk without
/// mapping or loading tensor payloads.
public func readFileHeaderBlocking(path: &string) -> Result<Header> {
    let opts = ParseOptions.new()
    readFileHeaderWithBlocking(path, &opts)
}

/// Reads and validates only the header of a `.gguf` file on disk with custom `ParseOptions`.
public func readFileHeaderWithBlocking(path: &string, opts: &ParseOptions) -> Result<Header> {
    let file = match File.openBlocking(path) {
        Ok(f) => f
        Err(e) => return Err(Error.fromIo(e))
    }
    let meta = match file.metadataBlocking() {
        Ok(m) => m
        Err(e) => return Err(Error.fromIo(e))
    }
    let total = meta.len()
    let buffered = BufReader.new(file)
    var src = ReaderSource.new(buffered, total)
    parseHeaderFromSource(&mut src, opts)
}

/// Zero-copy GGUF reader over a borrowed byte slice `&a [uint8]`.
@derive(Clone, Debug)
public struct Gguf<a> {
    header: Header
    data: &a [uint8]
}

implement<a> Gguf<a> {
    /// Parses and validates a `.gguf` byte buffer with zero tensor copying.
    public func deserialize(bytes: &a [uint8]) -> Result<Gguf<a>> {
        let opts = ParseOptions.new()
        Gguf.deserializeWith(bytes, &opts)
    }

    /// Parses and validates a `.gguf` byte buffer with custom `ParseOptions`.
    public func deserializeWith(bytes: &a [uint8], opts: &ParseOptions) -> Result<Gguf<a>> {
        let header = readHeaderWith(bytes, opts)?
        let dataStart = header.dataStart() as uint
        Ok(Gguf {
            header,
            data: &bytes[dataStart..],
        })
    }

    public func header(&self) -> &Header { &self.header }
    public func info(&self, name: &string) -> Option<&TensorInfo> { self.header.info(name) }
    public func names(&self) -> &[string] { self.header.names() }
    public func contains(&self, name: &string) -> bool { self.header.contains(name) }
    public func len(&self) -> uint { self.header.len() }
    public func isEmpty(&self) -> bool { self.header.isEmpty() }

    /// Borrows a zero-copy `TensorView` pointing directly into the backing slice.
    public func tensor(&self, name: &string) -> Result<TensorView<a>> {
        let info = match self.header.info(name) {
            Some(i) => i
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        let start = info.offset() as uint
        let end = start + (info.nbytes() as uint)
        Ok(TensorView.fromValidated(info.ggmlType(), info.ggmlDims().toVec(), &self.data[start..end]))
    }

    /// Borrows all `(name, TensorView)` pairs in directory order.
    public func tensors(&self) -> Vec<(&string, TensorView<a>)> {
        let names = self.header.names()
        var out: Vec<(&string, TensorView<a>)> = Vec.withCapacity(names.len())
        var i: uint = 0
        while i < names.len() {
            let name = &names[i]
            let info = self.header.info(name.asStr()).unwrap()
            let start = info.offset() as uint
            let end = start + (info.nbytes() as uint)
            let view = TensorView.fromValidated(info.ggmlType(), info.ggmlDims().toVec(), &self.data[start..end])
            out.push((name, view))
            i += 1
        }
        out
    }
}
