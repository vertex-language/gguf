/// Typed GGUF metadata value types (`ValueType`, `MetaValue`, `MetaArray`).
package gguf

/// Wire value type tag for GGUF metadata entries (`0..=12`).
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum ValueType {
    Uint8
    Int8
    Uint16
    Int16
    Uint32
    Int32
    Float32
    Bool
    String
    Array
    Uint64
    Int64
    Float64
}

implement ValueType {
    public func fromU32(id: uint32) -> Result<ValueType> {
        match id {
            0 => Ok(ValueType.Uint8)
            1 => Ok(ValueType.Int8)
            2 => Ok(ValueType.Uint16)
            3 => Ok(ValueType.Int16)
            4 => Ok(ValueType.Uint32)
            5 => Ok(ValueType.Int32)
            6 => Ok(ValueType.Float32)
            7 => Ok(ValueType.Bool)
            8 => Ok(ValueType.String)
            9 => Ok(ValueType.Array)
            10 => Ok(ValueType.Uint64)
            11 => Ok(ValueType.Int64)
            12 => Ok(ValueType.Float64)
            _ => Err(Error.new(
                ErrorKind.UnsupportedValueType,
                format("unsupported GGUF metadata value type id {id}"),
            ))
        }
    }

    public func toU32(&self) -> uint32 {
        match *self {
            ValueType.Uint8 => 0
            ValueType.Int8 => 1
            ValueType.Uint16 => 2
            ValueType.Int16 => 3
            ValueType.Uint32 => 4
            ValueType.Int32 => 5
            ValueType.Float32 => 6
            ValueType.Bool => 7
            ValueType.String => 8
            ValueType.Array => 9
            ValueType.Uint64 => 10
            ValueType.Int64 => 11
            ValueType.Float64 => 12
        }
    }

    /// Fixed byte size for scalar types, or `None` for variable-length types.
    public func scalarSize(&self) -> Option<uint64> {
        match *self {
            ValueType.Uint8 | ValueType.Int8 | ValueType.Bool => Some(1)
            ValueType.Uint16 | ValueType.Int16 => Some(2)
            ValueType.Uint32 | ValueType.Int32 | ValueType.Float32 => Some(4)
            ValueType.Uint64 | ValueType.Int64 | ValueType.Float64 => Some(8)
            ValueType.String | ValueType.Array => None
        }
    }

    /// Minimum encoded byte size of one value of this type on the wire.
    public func minEncodedBytes(&self) -> uint64 {
        match self.scalarSize() {
            Some(n) => n
            None => match *self {
                ValueType.String => 8
                ValueType.Array => 12
                _ => 1
            }
        }
    }
}

/// Compact homogeneous array payload for `MetaValue.Array`.
@derive(Clone, Debug, PartialEq)
public enum MetaArray {
    Uint8(Vec<uint8>)
    Int8(Vec<int8>)
    Uint16(Vec<uint16>)
    Int16(Vec<int16>)
    Uint32(Vec<uint32>)
    Int32(Vec<int32>)
    Float32(Vec<float32>)
    Bool(Vec<bool>)
    String(Vec<string>)
    Uint64(Vec<uint64>)
    Int64(Vec<int64>)
    Float64(Vec<float64>)
    Nested(Vec<MetaArray>)
}

implement MetaArray {
    public func elemType(&self) -> ValueType {
        match self {
            MetaArray.Uint8(_) => ValueType.Uint8
            MetaArray.Int8(_) => ValueType.Int8
            MetaArray.Uint16(_) => ValueType.Uint16
            MetaArray.Int16(_) => ValueType.Int16
            MetaArray.Uint32(_) => ValueType.Uint32
            MetaArray.Int32(_) => ValueType.Int32
            MetaArray.Float32(_) => ValueType.Float32
            MetaArray.Bool(_) => ValueType.Bool
            MetaArray.String(_) => ValueType.String
            MetaArray.Uint64(_) => ValueType.Uint64
            MetaArray.Int64(_) => ValueType.Int64
            MetaArray.Float64(_) => ValueType.Float64
            MetaArray.Nested(_) => ValueType.Array
        }
    }

    public func len(&self) -> uint {
        match self {
            MetaArray.Uint8(v) => v.len()
            MetaArray.Int8(v) => v.len()
            MetaArray.Uint16(v) => v.len()
            MetaArray.Int16(v) => v.len()
            MetaArray.Uint32(v) => v.len()
            MetaArray.Int32(v) => v.len()
            MetaArray.Float32(v) => v.len()
            MetaArray.Bool(v) => v.len()
            MetaArray.String(v) => v.len()
            MetaArray.Uint64(v) => v.len()
            MetaArray.Int64(v) => v.len()
            MetaArray.Float64(v) => v.len()
            MetaArray.Nested(v) => v.len()
        }
    }

    public func isEmpty(&self) -> bool {
        self.len() == 0
    }
}

/// Typed GGUF metadata value.
@derive(Clone, Debug, PartialEq)
public enum MetaValue {
    Uint8(uint8)
    Int8(int8)
    Uint16(uint16)
    Int16(int16)
    Uint32(uint32)
    Int32(int32)
    Float32(float32)
    Bool(bool)
    String(string)
    Array(MetaArray)
    Uint64(uint64)
    Int64(int64)
    Float64(float64)
    /// Recorded when `ParseOptions.skipArraysOver` skips allocating a large array.
    SkippedArray { elemType: ValueType; len: uint64 }
}

implement MetaValue {
    public func valueType(&self) -> ValueType {
        match self {
            MetaValue.Uint8(_) => ValueType.Uint8
            MetaValue.Int8(_) => ValueType.Int8
            MetaValue.Uint16(_) => ValueType.Uint16
            MetaValue.Int16(_) => ValueType.Int16
            MetaValue.Uint32(_) => ValueType.Uint32
            MetaValue.Int32(_) => ValueType.Int32
            MetaValue.Float32(_) => ValueType.Float32
            MetaValue.Bool(_) => ValueType.Bool
            MetaValue.String(_) => ValueType.String
            MetaValue.Array(_) => ValueType.Array
            MetaValue.Uint64(_) => ValueType.Uint64
            MetaValue.Int64(_) => ValueType.Int64
            MetaValue.Float64(_) => ValueType.Float64
            MetaValue.SkippedArray { elemType: _, len: _ } => ValueType.Array
        }
    }

    public func asString(&self) -> Option<&string> {
        match self {
            MetaValue.String(s) => Some(s.asStr())
            _ => None
        }
    }

    public func asBool(&self) -> Option<bool> {
        match *self {
            MetaValue.Bool(b) => Some(b)
            _ => None
        }
    }

    public func asU32(&self) -> Option<uint32> {
        match *self {
            MetaValue.Uint8(v) => Some(v as uint32)
            MetaValue.Uint16(v) => Some(v as uint32)
            MetaValue.Uint32(v) => Some(v)
            MetaValue.Uint64(v) => if v <= (uint32.MAX as uint64) { Some(v as uint32) } else { None }
            _ => None
        }
    }

    public func asU64(&self) -> Option<uint64> {
        match *self {
            MetaValue.Uint8(v) => Some(v as uint64)
            MetaValue.Uint16(v) => Some(v as uint64)
            MetaValue.Uint32(v) => Some(v as uint64)
            MetaValue.Uint64(v) => Some(v)
            _ => None
        }
    }

    public func asI32(&self) -> Option<int32> {
        match *self {
            MetaValue.Int8(v) => Some(v as int32)
            MetaValue.Int16(v) => Some(v as int32)
            MetaValue.Int32(v) => Some(v)
            MetaValue.Int64(v) => if v >= (int32.MIN as int64) && v <= (int32.MAX as int64) { Some(v as int32) } else { None }
            _ => None
        }
    }

    public func asI64(&self) -> Option<int64> {
        match *self {
            MetaValue.Int8(v) => Some(v as int64)
            MetaValue.Int16(v) => Some(v as int64)
            MetaValue.Int32(v) => Some(v as int64)
            MetaValue.Int64(v) => Some(v)
            _ => None
        }
    }

    public func asF32(&self) -> Option<float32> {
        match *self {
            MetaValue.Float32(v) => Some(v)
            _ => None
        }
    }

    public func asF64(&self) -> Option<float64> {
        match *self {
            MetaValue.Float32(v) => Some(v as float64)
            MetaValue.Float64(v) => Some(v)
            _ => None
        }
    }

    public func asArray(&self) -> Option<&MetaArray> {
        match self {
            MetaValue.Array(a) => Some(a)
            _ => None
        }
    }

    public func asStringArray(&self) -> Option<&[string]> {
        match self {
            MetaValue.Array(MetaArray.String(v)) => Some(v.asSlice())
            _ => None
        }
    }

    public func asF32Array(&self) -> Option<&[float32]> {
        match self {
            MetaValue.Array(MetaArray.Float32(v)) => Some(v.asSlice())
            _ => None
        }
    }

    public func asI32Array(&self) -> Option<&[int32]> {
        match self {
            MetaValue.Array(MetaArray.Int32(v)) => Some(v.asSlice())
            _ => None
        }
    }

    public func asU32Array(&self) -> Option<&[uint32]> {
        match self {
            MetaValue.Array(MetaArray.Uint32(v)) => Some(v.asSlice())
            _ => None
        }
    }
}
