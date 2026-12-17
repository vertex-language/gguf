/// Zero-copy memory-mapped `.gguf` file reader (`MmapFile`).
package gguf

@cfg(feature = "mmap")
import { Mmap } from "fs"

/// Memory-mapped `.gguf` file backed by `std/fs.Mmap`.
///
/// Maps multi-gigabyte quantized checkpoints into virtual memory without copying
/// tensor payloads into heap RAM; pages are faulted in by the OS only on access.
@cfg(feature = "mmap")
@derive(Debug)
public struct MmapFile {
    mmap: Mmap
    header: Header
}

@cfg(feature = "mmap")
implement MmapFile {
    /// Opens and memory-maps `path`, validating the header and all tensor offsets.
    public func openBlocking(path: &string) -> Result<MmapFile> {
        let opts = ParseOptions.new()
        MmapFile.openWithBlocking(path, &opts)
    }

    /// Opens and memory-maps `path` with custom `ParseOptions`.
    public func openWithBlocking(path: &string, opts: &ParseOptions) -> Result<MmapFile> {
        let mmap = match Mmap.openPathBlocking(path) {
            Ok(m) => m
            Err(e) => return Err(Error.fromIo(e))
        }
        let header = readHeaderWith(mmap.asBytes(), opts)?
        Ok(MmapFile { mmap, header })
    }

    public func header(&self) -> &Header { &self.header }
    public func info(&self, name: &string) -> Option<&TensorInfo> { self.header.info(name) }
    public func names(&self) -> &[string] { self.header.names() }
    public func contains(&self, name: &string) -> bool { self.header.contains(name) }
    public func len(&self) -> uint { self.header.len() }
    public func isEmpty(&self) -> bool { self.header.isEmpty() }

    /// Borrows a zero-copy `TensorView` pointing directly into the mapped pages.
    public func tensor<a>(&a self, name: &string) -> Result<TensorView<a>> {
        let info = match self.header.info(name) {
            Some(i) => i
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        let all = self.mmap.asBytes()
        let start = (self.header.dataStart() + info.offset()) as uint
        let end = start + (info.nbytes() as uint)
        Ok(TensorView.fromValidated(info.ggmlType(), info.ggmlDims().toVec(), &all[start..end]))
    }

    /// Borrows all `(name, TensorView)` pairs in directory order.
    public func tensors<a>(&a self) -> Vec<(&a string, TensorView<a>)> {
        let names = self.header.names()
        let all = self.mmap.asBytes()
        let base = self.header.dataStart()
        var out: Vec<(&a string, TensorView<a>)> = Vec.withCapacity(names.len())
        var i: uint = 0
        while i < names.len() {
            let name = &names[i]
            let info = self.header.info(name.asStr()).unwrap()
            let start = (base + info.offset()) as uint
            let end = start + (info.nbytes() as uint)
            let view = TensorView.fromValidated(info.ggmlType(), info.ggmlDims().toVec(), &all[start..end])
            out.push((name, view))
            i += 1
        }
        out
    }
}
