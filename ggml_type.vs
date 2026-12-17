/// GGML tensor element and quantization types (`GgmlType`) and exact layout math.
package gguf

/// Maximum number of tensor dimensions in GGML (`GGML_MAX_DIMS`).
public const MAX_DIMS: uint = 4

/// Maximum signed 64-bit dimension accepted by GGML (`int64.MAX`).
public const MAX_DIM_SIZE: uint64 = 9223372036854775807

/// GGML tensor data type discriminant (matching `enum ggml_type` in `ggml.h`).
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum GgmlType {
    F32
    F16
    Q4_0
    Q4_1
    Q5_0
    Q5_1
    Q8_0
    Q8_1
    Q2_K
    Q3_K
    Q4_K
    Q5_K
    Q6_K
    Q8_K
    IQ2_XXS
    IQ2_XS
    IQ3_XXS
    IQ1_S
    IQ4_NL
    IQ3_S
    IQ2_S
    IQ4_XS
    I8
    I16
    I32
    I64
    F64
    IQ1_M
    BF16
    TQ1_0
    TQ2_0
    MXFP4
    NVFP4
    Q1_0
    Q2_0
    F8_E4M3
    PTQ1_0
}

implement GgmlType {
    /// Decodes a wire `uint32` GGML type ID.
    public func fromU32(id: uint32) -> Result<GgmlType> {
        match id {
            0 => Ok(GgmlType.F32)
            1 => Ok(GgmlType.F16)
            2 => Ok(GgmlType.Q4_0)
            3 => Ok(GgmlType.Q4_1)
            6 => Ok(GgmlType.Q5_0)
            7 => Ok(GgmlType.Q5_1)
            8 => Ok(GgmlType.Q8_0)
            9 => Ok(GgmlType.Q8_1)
            10 => Ok(GgmlType.Q2_K)
            11 => Ok(GgmlType.Q3_K)
            12 => Ok(GgmlType.Q4_K)
            13 => Ok(GgmlType.Q5_K)
            14 => Ok(GgmlType.Q6_K)
            15 => Ok(GgmlType.Q8_K)
            16 => Ok(GgmlType.IQ2_XXS)
            17 => Ok(GgmlType.IQ2_XS)
            18 => Ok(GgmlType.IQ3_XXS)
            19 => Ok(GgmlType.IQ1_S)
            20 => Ok(GgmlType.IQ4_NL)
            21 => Ok(GgmlType.IQ3_S)
            22 => Ok(GgmlType.IQ2_S)
            23 => Ok(GgmlType.IQ4_XS)
            24 => Ok(GgmlType.I8)
            25 => Ok(GgmlType.I16)
            26 => Ok(GgmlType.I32)
            27 => Ok(GgmlType.I64)
            28 => Ok(GgmlType.F64)
            29 => Ok(GgmlType.IQ1_M)
            30 => Ok(GgmlType.BF16)
            34 => Ok(GgmlType.TQ1_0)
            35 => Ok(GgmlType.TQ2_0)
            39 => Ok(GgmlType.MXFP4)
            40 => Ok(GgmlType.NVFP4)
            41 => Ok(GgmlType.Q1_0)
            42 => Ok(GgmlType.Q2_0)
            43 => Ok(GgmlType.F8_E4M3)
            143 => Ok(GgmlType.PTQ1_0)
            _ => Err(Error.new(
                ErrorKind.UnsupportedType,
                format("unsupported GGML tensor type id {id}"),
            ))
        }
    }

    /// Returns the wire `uint32` GGML type ID.
    public func toU32(&self) -> uint32 {
        match *self {
            GgmlType.F32 => 0
            GgmlType.F16 => 1
            GgmlType.Q4_0 => 2
            GgmlType.Q4_1 => 3
            GgmlType.Q5_0 => 6
            GgmlType.Q5_1 => 7
            GgmlType.Q8_0 => 8
            GgmlType.Q8_1 => 9
            GgmlType.Q2_K => 10
            GgmlType.Q3_K => 11
            GgmlType.Q4_K => 12
            GgmlType.Q5_K => 13
            GgmlType.Q6_K => 14
            GgmlType.Q8_K => 15
            GgmlType.IQ2_XXS => 16
            GgmlType.IQ2_XS => 17
            GgmlType.IQ3_XXS => 18
            GgmlType.IQ1_S => 19
            GgmlType.IQ4_NL => 20
            GgmlType.IQ3_S => 21
            GgmlType.IQ2_S => 22
            GgmlType.IQ4_XS => 23
            GgmlType.I8 => 24
            GgmlType.I16 => 25
            GgmlType.I32 => 26
            GgmlType.I64 => 27
            GgmlType.F64 => 28
            GgmlType.IQ1_M => 29
            GgmlType.BF16 => 30
            GgmlType.TQ1_0 => 34
            GgmlType.TQ2_0 => 35
            GgmlType.MXFP4 => 39
            GgmlType.NVFP4 => 40
            GgmlType.Q1_0 => 41
            GgmlType.Q2_0 => 42
            GgmlType.F8_E4M3 => 43
            GgmlType.PTQ1_0 => 143
        }
    }

    /// Returns the canonical GGML display name.
    public func asStr(&self) -> &static string {
        match *self {
            GgmlType.F32 => "F32"
            GgmlType.F16 => "F16"
            GgmlType.Q4_0 => "Q4_0"
            GgmlType.Q4_1 => "Q4_1"
            GgmlType.Q5_0 => "Q5_0"
            GgmlType.Q5_1 => "Q5_1"
            GgmlType.Q8_0 => "Q8_0"
            GgmlType.Q8_1 => "Q8_1"
            GgmlType.Q2_K => "Q2_K"
            GgmlType.Q3_K => "Q3_K"
            GgmlType.Q4_K => "Q4_K"
            GgmlType.Q5_K => "Q5_K"
            GgmlType.Q6_K => "Q6_K"
            GgmlType.Q8_K => "Q8_K"
            GgmlType.IQ2_XXS => "IQ2_XXS"
            GgmlType.IQ2_XS => "IQ2_XS"
            GgmlType.IQ3_XXS => "IQ3_XXS"
            GgmlType.IQ1_S => "IQ1_S"
            GgmlType.IQ4_NL => "IQ4_NL"
            GgmlType.IQ3_S => "IQ3_S"
            GgmlType.IQ2_S => "IQ2_S"
            GgmlType.IQ4_XS => "IQ4_XS"
            GgmlType.I8 => "I8"
            GgmlType.I16 => "I16"
            GgmlType.I32 => "I32"
            GgmlType.I64 => "I64"
            GgmlType.F64 => "F64"
            GgmlType.IQ1_M => "IQ1_M"
            GgmlType.BF16 => "BF16"
            GgmlType.TQ1_0 => "TQ1_0"
            GgmlType.TQ2_0 => "TQ2_0"
            GgmlType.MXFP4 => "MXFP4"
            GgmlType.NVFP4 => "NVFP4"
            GgmlType.Q1_0 => "Q1_0"
            GgmlType.Q2_0 => "Q2_0"
            GgmlType.F8_E4M3 => "F8_E4M3"
            GgmlType.PTQ1_0 => "PTQ1_0"
        }
    }

    /// Number of logical elements per quantization block (`1` for scalar types).
    public func blockSize(&self) -> uint64 {
        match *self {
            GgmlType.F32 | GgmlType.F16 | GgmlType.BF16 | GgmlType.F64 | GgmlType.F8_E4M3 => 1
            GgmlType.I8 | GgmlType.I16 | GgmlType.I32 | GgmlType.I64 => 1
            GgmlType.Q4_0 | GgmlType.Q4_1 | GgmlType.Q5_0 | GgmlType.Q5_1 => 32
            GgmlType.Q8_0 | GgmlType.Q8_1 | GgmlType.IQ4_NL | GgmlType.MXFP4 => 32
            GgmlType.NVFP4 | GgmlType.Q2_0 => 64
            GgmlType.Q1_0 | GgmlType.PTQ1_0 => 128
            GgmlType.Q2_K | GgmlType.Q3_K | GgmlType.Q4_K | GgmlType.Q5_K | GgmlType.Q6_K | GgmlType.Q8_K => 256
            GgmlType.IQ2_XXS | GgmlType.IQ2_XS | GgmlType.IQ3_XXS | GgmlType.IQ1_S => 256
            GgmlType.IQ3_S | GgmlType.IQ2_S | GgmlType.IQ4_XS | GgmlType.IQ1_M => 256
            GgmlType.TQ1_0 | GgmlType.TQ2_0 => 256
        }
    }

    /// Byte size of one quantization block (or one scalar element).
    public func typeSize(&self) -> uint64 {
        match *self {
            GgmlType.I8 | GgmlType.F8_E4M3 => 1
            GgmlType.I16 | GgmlType.F16 | GgmlType.BF16 => 2
            GgmlType.I32 | GgmlType.F32 => 4
            GgmlType.I64 | GgmlType.F64 => 8
            GgmlType.MXFP4 => 17
            GgmlType.Q4_0 | GgmlType.IQ4_NL | GgmlType.Q1_0 | GgmlType.Q2_0 => 18
            GgmlType.Q4_1 => 20
            GgmlType.Q5_0 => 22
            GgmlType.Q5_1 => 24
            GgmlType.PTQ1_0 => 28
            GgmlType.Q8_0 => 34
            GgmlType.Q8_1 | GgmlType.NVFP4 => 36
            GgmlType.IQ1_S => 50
            GgmlType.TQ1_0 => 54
            GgmlType.IQ1_M => 56
            GgmlType.IQ2_XXS | GgmlType.TQ2_0 => 66
            GgmlType.IQ2_XS => 74
            GgmlType.IQ2_S => 82
            GgmlType.Q2_K => 84
            GgmlType.IQ3_XXS => 98
            GgmlType.Q3_K | GgmlType.IQ3_S => 110
            GgmlType.IQ4_XS => 136
            GgmlType.Q4_K => 144
            GgmlType.Q5_K => 176
            GgmlType.Q6_K => 210
            GgmlType.Q8_K => 292
        }
    }

    /// Returns `true` if this type is block-quantized (`blockSize() > 1`).
    public func isQuantized(&self) -> bool {
        self.blockSize() > 1
    }

    /// Computes exact byte size for a tensor with GGML innermost-first dimensions.
    ///
    /// Validates `dims.len() <= MAX_DIMS`, every `dim <= int64.MAX`, block-size
    /// divisibility of `ne0`, and overflow-safe multiplication.
    public func nbytes(&self, ggmlDims: &[uint64]) -> Result<uint64> {
        if ggmlDims.len() > MAX_DIMS {
            return Err(Error.new(
                ErrorKind.InvalidDimensions,
                format("tensor has {} dimensions (maximum is {MAX_DIMS})", ggmlDims.len()),
            ))
        }
        var i: uint = 0
        while i < ggmlDims.len() {
            if ggmlDims[i] > MAX_DIM_SIZE {
                return Err(Error.new(
                    ErrorKind.InvalidDimensions,
                    format("dimension {} exceeds int64.MAX", ggmlDims[i]),
                ))
            }
            i += 1
        }
        let bs = self.blockSize()
        let ts = self.typeSize()
        if ggmlDims.len() == 0 {
            if bs != 1 {
                return Err(Error.new(
                    ErrorKind.InvalidDimensions,
                    format("0-D scalar tensor cannot use quantized type {}", self.asStr()),
                ))
            }
            return Ok(ts)
        }
        let ne0 = ggmlDims[0]
        if ne0 % bs != 0 {
            return Err(Error.new(
                ErrorKind.InvalidDimensions,
                format(
                    "innermost dimension {ne0} is not divisible by {} block size {bs}",
                    self.asStr(),
                ),
            ))
        }
        var rows: uint64 = 1
        var d: uint = 1
        while d < ggmlDims.len() {
            rows = checkedMulU64(rows, ggmlDims[d])?
            d += 1
        }
        let blocksPerRow = ne0 / bs
        let rowBytes = checkedMulU64(blocksPerRow, ts)?
        checkedMulU64(rowBytes, rows)
    }
}

internal func checkedMulU64(a: uint64, b: uint64) -> Result<uint64> {
    if a == 0 || b == 0 {
        return Ok(0)
    }
    if a > (uint64.MAX / b) {
        return Err(Error.new(ErrorKind.IntegerOverflow, format("uint64 overflow: {a} * {b}")))
    }
    Ok(a * b)
}

internal func checkedAddU64(a: uint64, b: uint64) -> Result<uint64> {
    if a > (uint64.MAX - b) {
        return Err(Error.new(ErrorKind.IntegerOverflow, format("uint64 overflow: {a} + {b}")))
    }
    Ok(a + b)
}
