/// Error types for the `gguf` package.
package gguf

import { Display, Formatter, Error as FmtError } from "fmt"
import { Error as IoError } from "io"
import { Result as StdResult } from "result"

/// Category of failure returned by GGUF parsing, validation, I/O, or writing.
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum ErrorKind {
    InvalidMagic
    UnsupportedVersion
    UnsupportedEndianness
    InvalidAlignment
    UnexpectedEof
    InvalidUtf8
    InvalidBool
    UnsupportedValueType
    UnsupportedType
    DuplicateKey
    DuplicateTensor
    InvalidDimensions
    UnalignedOffset
    OverlappingTensors
    OffsetOutOfBounds
    IntegerOverflow
    LimitExceeded
    TensorNotFound
    InvalidSplit
    AmbiguousDirectory
    Io
}

/// Error returned by GGUF operations.
@derive(Clone, Debug)
public struct Error {
    kind: ErrorKind
    message: string
}

implement Error {
    public func new(kind: ErrorKind, message: string) -> Error {
        Error { kind, message }
    }

    public func fromIo(err: IoError) -> Error {
        Error {
            kind: ErrorKind.Io,
            message: format("{err}"),
        }
    }

    public func kind(&self) -> ErrorKind {
        self.kind
    }

    public func message(&self) -> &string {
        self.message.asStr()
    }
}

implement From<IoError> for Error {
    func from(err: IoError) -> Error { Error.fromIo(err) }
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) raises FmtError {
        f.writeStr(self.message.asStr())?
    }
}

/// Convenience `Result` alias for `gguf`.
public type Result<T> = StdResult<T, Error>
