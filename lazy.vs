/// Streaming on-demand `.gguf` file reader (`LazyFile`).
///
/// Reads only the header on open and seeks + reads individual tensors on demand,
/// working both with and without the `mmap` feature.
package gguf

import { File } from "fs"
import { BlockingReader, BufReader, SeekFrom } from "io"

/// Streaming file reader for `.gguf` that loads tensors on demand.
public struct LazyFile {
    file: File
    header: Header
}

implement LazyFile {
    /// Opens `path`, reads and validates the header, and keeps the file handle
    /// ready for on-demand tensor reads.
    public func openBlocking(path: &string) -> Result<LazyFile> {
        let opts = ParseOptions.new()
        LazyFile.openWithBlocking(path, &opts)
    }

    /// Opens `path` with custom `ParseOptions`.
    public func openWithBlocking(path: &string, opts: &ParseOptions) -> Result<LazyFile> {
        let header = readFileHeaderWithBlocking(path, opts)?
        let file = match File.openBlocking(path) {
            Ok(f) => f
            Err(e) => return Err(Error.fromIo(e))
        }
        Ok(LazyFile { file, header })
    }

    public func header(&self) -> &Header { &self.header }
    public func info(&self, name: &string) -> Option<&TensorInfo> { self.header.info(name) }
    public func names(&self) -> &[string] { self.header.names() }
    public func contains(&self, name: &string) -> bool { self.header.contains(name) }
    public func len(&self) -> uint { self.header.len() }
    public func isEmpty(&self) -> bool { self.header.isEmpty() }

    /// Reads the raw bytes of tensor `name` into a newly allocated `Vec<uint8>`.
    public func readTensorBlocking(&mut self, name: &string) -> Result<Vec<uint8>> {
        let nbytes = match self.header.info(name) {
            Some(i) => i.nbytes() as uint
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        var out = vec[0 as uint8; nbytes]
        self.readTensorIntoBlocking(name, out.asMutSlice())?
        Ok(out)
    }

    /// Reads the raw bytes of tensor `name` into caller-provided `dst` (which
    /// must match `info.nbytes()`).
    public func readTensorIntoBlocking(&mut self, name: &string, dst: &mut [uint8]) -> Result<()> {
        let info = match self.header.info(name) {
            Some(i) => i
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        let expected = info.nbytes() as uint
        if dst.len() != expected {
            return Err(Error.new(
                ErrorKind.InvalidDimensions,
                format("destination buffer has {} bytes, but tensor `{name}` requires {expected} bytes", dst.len()),
            ))
        }
        if expected == 0 {
            return Ok(())
        }
        let absOffset = self.header.dataStart() + info.offset()
        match self.file.seekBlocking(SeekFrom.Start(absOffset)) {
            Ok(_) => {}
            Err(e) => return Err(Error.fromIo(e))
        }
        var filled: uint = 0
        while filled < expected {
            match self.file.readBlocking(&mut dst[filled..]) {
                Ok(0) => {
                    return Err(Error.new(
                        ErrorKind.UnexpectedEof,
                        format("unexpected EOF reading tensor `{name}` after {filled}/{expected} bytes"),
                    ))
                }
                Ok(n) => { filled += n }
                Err(e) => return Err(Error.fromIo(e))
            }
        }
        Ok(())
    }
}
