/// Split-file GGUF discovery and unified single/multi-shard `Checkpoint` loader.
package gguf

import { HashMap } from "collections"
import { metadataBlocking, readDirBlocking } from "fs"
import { Path } from "path"

/// Parsed components of a standard split GGUF filename (`<prefix>-00001-of-00003.gguf`).
@derive(Clone, Debug, PartialEq, Eq)
public struct SplitFilename {
    public prefix: string
    public index: uint32
    public count: uint32
}

/// Formats a split GGUF shard filename: `<prefix>-00001-of-00003.gguf` (1-based `index`).
public func formatSplitFilename(prefix: &string, index: uint32, count: uint32) -> string {
    format("{prefix}-{index:05}-of-{count:05}.gguf")
}

/// Parses `<prefix>-NNNNN-of-MMMMM.gguf` (where NNNNN and MMMMM are 5-digit numbers).
public func parseSplitFilename(filename: &string) -> Option<SplitFilename> {
    if !filename.endsWith(".gguf") {
        return None
    }
    let stem = &filename[..filename.len() - 5]
    // Minimum suffix is "-00001-of-00002" (15 bytes) plus >= 1 prefix byte.
    if stem.len() < 16 {
        return None
    }
    let splitAt = stem.len() - 15
    let prefix = &stem[..splitAt]
    let suffix = &stem[splitAt..]
    let sbytes = suffix.asBytes()
    if sbytes[0] != 0x2d || sbytes[6] != 0x2d || sbytes[7] != 0x6f || sbytes[8] != 0x66 || sbytes[9] != 0x2d {
        return None
    }
    let idx = parseFiveDigits(&sbytes[1..6])?
    let cnt = parseFiveDigits(&sbytes[10..15])?
    if cnt == 0 || idx == 0 || idx > cnt {
        return None
    }
    Some(SplitFilename {
        prefix: String.from(prefix),
        index: idx,
        count: cnt,
    })
}

internal func parseFiveDigits(b: &[uint8]) -> Option<uint32> {
    if b.len() != 5 {
        return None
    }
    var val: uint32 = 0
    var i: uint = 0
    while i < 5 {
        if b[i] < 0x30 || b[i] > 0x39 {
            return None
        }
        val = val * 10 + ((b[i] - 0x30) as uint32)
        i += 1
    }
    Some(val)
}

internal func resolveCheckpointShards(path: &string) -> Result<Vec<string>> {
    let meta = match metadataBlocking(path) {
        Ok(m) => m
        Err(e) => return Err(Error.fromIo(e))
    }
    if meta.isDir() {
        return resolveDirShards(path)
    }
    resolveFileShards(path)
}

internal func resolveDirShards(dirPath: &string) -> Result<Vec<string>> {
    let entries = match readDirBlocking(dirPath) {
        Ok(es) => es
        Err(e) => return Err(Error.fromIo(e))
    }
    var ggufFiles: Vec<string> = Vec.new()
    var i: uint = 0
    while i < entries.len() {
        let name = entries[i].fileName()
        if name.endsWith(".gguf") {
            ggufFiles.push(String.from(name))
        }
        i += 1
    }
    if ggufFiles.isEmpty() {
        return Err(Error.new(
            ErrorKind.InvalidSplit,
            format("directory `{dirPath}` contains no .gguf files"),
        ))
    }
    // Sort filenames lexicographically for deterministic checks.
    sortStrings(ggufFiles.asMutSlice())
    if ggufFiles.len() == 1 {
        let full = Path.from(dirPath).join(ggufFiles[0].asStr())
        return resolveFileShards(full.asStr())
    }
    // Check if all `.gguf` files belong to a single split set.
    let firstSplit = match parseSplitFilename(ggufFiles[0].asStr()) {
        Some(s) => s
        None => {
            return Err(Error.new(
                ErrorKind.AmbiguousDirectory,
                format(
                    "directory `{dirPath}` contains {} unrelated .gguf files; pass an explicit file path",
                    ggufFiles.len(),
                ),
            ))
        }
    }
    var j: uint = 1
    while j < ggufFiles.len() {
        match parseSplitFilename(ggufFiles[j].asStr()) {
            Some(s) => {
                if s.prefix != firstSplit.prefix || s.count != firstSplit.count {
                    return Err(Error.new(
                        ErrorKind.AmbiguousDirectory,
                        format(
                            "directory `{dirPath}` contains multiple .gguf checkpoints; pass an explicit file path",
                        ),
                    ))
                }
            }
            None => {
                return Err(Error.new(
                    ErrorKind.AmbiguousDirectory,
                    format(
                        "directory `{dirPath}` contains multiple .gguf files; pass an explicit file path",
                    ),
                ))
            }
        }
        j += 1
    }
    let firstPath = Path.from(dirPath).join(ggufFiles[0].asStr())
    resolveFileShards(firstPath.asStr())
}

internal func resolveFileShards(filePath: &string) -> Result<Vec<string>> {
    let p = Path.from(filePath)
    let fileName = match p.fileName() {
        Some(f) => String.from(f)
        None => String.from(filePath)
    }
    match parseSplitFilename(fileName.asStr()) {
        Some(split) => {
            if split.count <= 1 {
                var out: Vec<string> = Vec.withCapacity(1)
                out.push(String.from(filePath))
                return Ok(out)
            }
            let parent = match p.parent() {
                Some(dir) => Path.from(dir)
                None => Path.from(".")
            }
            var shards: Vec<string> = Vec.withCapacity(split.count as uint)
            var idx: uint32 = 1
            while idx <= split.count {
                let name = formatSplitFilename(split.prefix.asStr(), idx, split.count)
                let shardPath = parent.join(name.asStr())
                match metadataBlocking(shardPath.asStr()) {
                    Ok(_) => {}
                    Err(_) => {
                        return Err(Error.new(
                            ErrorKind.InvalidSplit,
                            format("missing split shard {idx}/{} at `{}`", split.count, shardPath.asStr()),
                        ))
                    }
                }
                shards.push(shardPath.intoString())
                idx += 1
            }
            Ok(shards)
        }
        None => {
            var out: Vec<string> = Vec.withCapacity(1)
            out.push(String.from(filePath))
            Ok(out)
        }
    }
}

internal func sortStrings(arr: &mut [string]) {
    let n = arr.len()
    var i: uint = 1
    while i < n {
        var j = i
        while j > 0 && arr[j - 1] > arr[j] {
            arr.swap(j - 1, j)
            j -= 1
        }
        i += 1
    }
}

/// Unified single-file or multi-shard memory-mapped GGUF checkpoint loader.
@cfg(feature = "mmap")
@derive(Debug)
public struct Checkpoint {
    shards: Vec<MmapFile>
    tensorShard: HashMap<string, uint>
    allNames: Vec<string>
}

@cfg(feature = "mmap")
implement Checkpoint {
    /// Opens a single `.gguf` file, any shard of a split GGUF checkpoint
    /// (`*-00001-of-0000N.gguf`), or a directory containing either.
    public func openBlocking(path: &string) -> Result<Checkpoint> {
        let opts = ParseOptions.new()
        Checkpoint.openWithBlocking(path, &opts)
    }

    /// Opens a single or split GGUF checkpoint with custom `ParseOptions`.
    public func openWithBlocking(path: &string, opts: &ParseOptions) -> Result<Checkpoint> {
        let shardPaths = resolveCheckpointShards(path)?
        let expectedCount = shardPaths.len() as uint64
        var shards: Vec<MmapFile> = Vec.withCapacity(shardPaths.len())
        var tensorShard: HashMap<string, uint> = HashMap.new()
        var allNames: Vec<string> = Vec.new()

        var si: uint = 0
        while si < shardPaths.len() {
            let shard = MmapFile.openWithBlocking(shardPaths[si].asStr(), opts)?
            if expectedCount > 1 {
                if let Some(sc) = shard.header().getU64("split.count") {
                    if sc != expectedCount {
                        return Err(Error.new(
                            ErrorKind.InvalidSplit,
                            format(
                                "shard `{}` reports split.count={sc}, expected {expectedCount}",
                                shardPaths[si],
                            ),
                        ))
                    }
                }
                if let Some(sn) = shard.header().getU64("split.no") {
                    if sn != (si as uint64) {
                        return Err(Error.new(
                            ErrorKind.InvalidSplit,
                            format(
                                "shard `{}` reports split.no={sn}, expected {si}",
                                shardPaths[si],
                            ),
                        ))
                    }
                }
            } else {
                // Single file that claims split.count > 1 without split filename
                if let Some(sc) = shard.header().getU64("split.count") {
                    if sc > 1 {
                        return Err(Error.new(
                            ErrorKind.InvalidSplit,
                            format(
                                "`{}` declares split.count={sc}, but filename does not match `*-00001-of-NNNNN.gguf`",
                                shardPaths[si],
                            ),
                        ))
                    }
                }
            }

            let names = shard.names()
            var ni: uint = 0
            while ni < names.len() {
                let tname = &names[ni]
                if tensorShard.containsKey(tname.asStr()) {
                    return Err(Error.new(
                        ErrorKind.DuplicateTensor,
                        format("duplicate tensor `{tname}` across split shards"),
                    ))
                }
                tensorShard.insert(tname.clone(), si)
                allNames.push(tname.clone())
                ni += 1
            }
            shards.push(shard)
            si += 1
        }

        // Validate total tensor count against shard 0's `split.tensors.count` when present.
        if expectedCount > 1 {
            if let Some(expectedTensors) = shards[0].header().getI64("split.tensors.count") {
                if expectedTensors >= 0 && (allNames.len() as int64) != expectedTensors {
                    return Err(Error.new(
                        ErrorKind.InvalidSplit,
                        format(
                            "split checkpoint has {} tensors across {expectedCount} shards, but split.tensors.count={expectedTensors}",
                            allNames.len(),
                        ),
                    ))
                }
            }
        }

        Ok(Checkpoint {
            shards,
            tensorShard,
            allNames,
        })
    }

    /// Primary header (from shard 0, which holds the model's full KV metadata).
    public func header(&self) -> &Header {
        self.shards[0].header()
    }

    /// Number of shard files backing this checkpoint.
    public func shardCount(&self) -> uint {
        self.shards.len()
    }

    /// Accesses a specific shard by 0-based index.
    public func shard(&self, index: uint) -> Option<&MmapFile> {
        if index < self.shards.len() {
            Some(&self.shards[index])
        } else {
            None
        }
    }

    /// All tensor names across every shard in shard order.
    public func names(&self) -> &[string] {
        self.allNames.asSlice()
    }

    public func contains(&self, name: &string) -> bool {
        self.tensorShard.containsKey(name)
    }

    public func len(&self) -> uint {
        self.allNames.len()
    }

    public func isEmpty(&self) -> bool {
        self.allNames.isEmpty()
    }

    /// Looks up `TensorInfo` across all shards.
    public func info(&self, name: &string) -> Option<&TensorInfo> {
        let idx = match self.tensorShard.get(name) {
            Some(i) => *i
            None => return None
        }
        self.shards[idx].info(name)
    }

    /// Borrows a zero-copy `TensorView` from whichever shard owns `name`.
    public func tensor<a>(&a self, name: &string) -> Result<TensorView<a>> {
        let idx = match self.tensorShard.get(name) {
            Some(i) => *i
            None => return Err(Error.new(ErrorKind.TensorNotFound, format("tensor `{name}` not found")))
        }
        self.shards[idx].tensor(name)
    }

    /// Borrows all `(name, TensorView)` pairs across every shard.
    public func tensors<a>(&a self) -> Vec<(&a string, TensorView<a>)> {
        var out: Vec<(&a string, TensorView<a>)> = Vec.withCapacity(self.allNames.len())
        var i: uint = 0
        while i < self.allNames.len() {
            let name = &self.allNames[i]
            let idx = *self.tensorShard.get(name.asStr()).unwrap()
            let view = self.shards[idx].tensor(name.asStr()).unwrap()
            out.push((name, view))
            i += 1
        }
        out
    }
}
