/// Zero-copy tensor view (`TensorView<a>`) with explicit GGML vs row-major shapes.
package gguf

/// Borrowed view of a tensor's raw bytes and validated metadata.
@derive(Clone, Debug)
public struct TensorView<a> {
    ggmlType: GgmlType
    ggmlDims: Vec<uint64>
    data: &a [uint8]
}

implement<a> TensorView<a> {
    /// Creates a validated `TensorView` from GGML innermost-first dimensions `[ne0, ne1, ...]`.
    public func new(ggmlType: GgmlType, ggmlDims: &[uint64], data: &a [uint8]) raises Error -> TensorView<a> {
        let expected = ggmlType.nbytes(ggmlDims)?
        if (data.len() as uint64) != expected {
            raise Error.new(
                ErrorKind.InvalidDimensions,
                format(
                    "tensor data length {} does not match {} {:?} (expected {expected} bytes)",
                    data.len(),
                    ggmlType.asStr(),
                    ggmlDims,
                ),
            )
        }
        var dims: Vec<uint64> = Vec.withCapacity(ggmlDims.len())
        var i: uint = 0
        while i < ggmlDims.len() {
            dims.push(ggmlDims[i])
            i += 1
        }
        TensorView { ggmlType, ggmlDims: dims, data }
    }

    /// Creates a validated `TensorView` from row-major dimensions `[..., rows, cols]`,
    /// reversing them into GGML innermost-first order `[cols, rows, ...]`.
    public func fromRowMajor(ggmlType: GgmlType, shape: &[uint], data: &a [uint8]) raises Error -> TensorView<a> {
        var dims: Vec<uint64> = Vec.withCapacity(shape.len())
        var i = shape.len()
        while i > 0 {
            i -= 1
            dims.push(shape[i] as uint64)
        }
        TensorView.new(ggmlType, dims.asSlice(), data)?
    }

    internal func fromValidated(ggmlType: GgmlType, ggmlDims: Vec<uint64>, data: &a [uint8]) -> TensorView<a> {
        TensorView { ggmlType, ggmlDims, data }
    }

    public func ggmlType(&self) -> GgmlType {
        self.ggmlType
    }

    /// Raw GGML innermost-first dimensions `[ne0, ne1, ...]`.
    public func ggmlDims(&self) -> &[uint64] {
        self.ggmlDims.asSlice()
    }

    /// Row-major shape `[..., ne1, ne0]` matching `safetensors` and `tensor`.
    public func shape(&self) -> Vec<uint> {
        reverseDimsToShape(self.ggmlDims.asSlice())
    }

    /// Raw byte slice of this tensor's data (borrowed with zero copies).
    public func data(&self) -> &a [uint8] {
        self.data
    }

    /// Exact byte length of this tensor.
    public func nbytes(&self) -> uint {
        self.data.len()
    }

    /// Total number of logical elements (`1` for a 0-D scalar).
    public func numElements(&self) -> uint64 {
        var total: uint64 = 1
        var i: uint = 0
        while i < self.ggmlDims.len() {
            total *= self.ggmlDims[i]
            i += 1
        }
        total
    }
}

internal func reverseDimsToShape(ggmlDims: &[uint64]) -> Vec<uint> {
    var out: Vec<uint> = Vec.withCapacity(ggmlDims.len())
    var i = ggmlDims.len()
    while i > 0 {
        i -= 1
        out.push(ggmlDims[i] as uint)
    }
    out
}
