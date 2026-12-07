//! Binary frame format. Header is 40 bytes, little-endian:
//!
//!   0..4   magic "CLMR"      4 version      5 kind       6 dtype      7 reserved
//!   8..12  epoch             12..20 request id           20..24 pos   24..28 n_tokens
//!   28..32 aux               32..36 payload_len          36..40 flags
//!
//! `aux` is kind-specific: stage index (hello), credits returned (credit), f32 scale bits
//! (int8 activations) or the token id (token).

use bytes::Bytes;
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub const MAGIC: [u8; 4] = *b"CLMR";
pub const WIRE_VERSION: u8 = 1;
pub const HEADER_LEN: usize = 40;
pub const MAX_PAYLOAD: u32 = 128 << 20;
/// Token frame flag: the tail sampled an end-of-sequence token.
pub const FLAG_EOS: u32 = 1;
/// Token frame flag: a stage's engine failed this request. The payload is a UTF-8 message.
/// The frame travels on around the ring to the head, which fails just this request.
pub const FLAG_FAILED: u32 = 2;
/// Longest failure message carried on the wire.
pub const MAX_FAIL_MSG: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Hello = 1,
    Activations = 2,
    Token = 3,
    Cancel = 4,
    Credit = 5,
    Close = 6,
    /// A request's settings (how the tail picks words), sent ahead of its first data. Only on
    /// rings whose every stage understands it (older stages reject unknown kinds).
    Params = 7,
    /// Speculative decoding: the draft model's guesses for the batch that follows (u32 token
    /// ids), passed down to the tail, which checks them. Only on rings that all understand it.
    Draft = 8,
    /// The tail's answer to a checked batch: the guesses it kept and then its own word (u32 ids;
    /// FLAG_EOS: the last is an end token). `pos`: the first word's position.
    Tokens = 9,
    /// An embedding model's answer: the text's vector (f32, little-endian), from the tail.
    Vector = 10,
}

impl Kind {
    fn from_u8(b: u8) -> Option<Kind> {
        Some(match b {
            1 => Kind::Hello,
            2 => Kind::Activations,
            3 => Kind::Token,
            4 => Kind::Cancel,
            5 => Kind::Credit,
            6 => Kind::Close,
            7 => Kind::Params,
            8 => Kind::Draft,
            9 => Kind::Tokens,
            10 => Kind::Vector,
            _ => return None,
        })
    }
    /// Data frames consume flow-control credit; control frames never block.
    pub fn is_data(self) -> bool {
        matches!(self, Kind::Activations | Kind::Token | Kind::Tokens | Kind::Vector)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    None = 0,
    F16 = 1,
    I8 = 2,
}

impl DType {
    fn from_u8(b: u8) -> Option<DType> {
        Some(match b {
            0 => DType::None,
            1 => DType::F16,
            2 => DType::I8,
            _ => return None,
        })
    }
    pub fn bytes_per_value(self) -> usize {
        match self {
            DType::F16 => 2,
            DType::I8 => 1,
            DType::None => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub kind: Kind,
    pub dtype: DType,
    pub epoch: u32,
    pub request: u64,
    pub pos: u32,
    pub n_tokens: u32,
    pub aux: u32,
    pub payload_len: u32,
    pub flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub header: Header,
    pub payload: Bytes,
}

/// Hidden-state activations for `n_tokens` tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Acts {
    pub dtype: DType,
    /// Dequantization scale for int8; 1.0 otherwise.
    pub scale: f32,
    pub n_tokens: u32,
    pub data: Bytes,
}

impl Frame {
    fn base(kind: Kind) -> Header {
        Header { kind, dtype: DType::None, epoch: 0, request: 0, pos: 0, n_tokens: 0, aux: 0, payload_len: 0, flags: 0 }
    }

    pub fn ctrl(kind: Kind, epoch: u32, request: u64, aux: u32) -> Frame {
        Frame { header: Header { epoch, request, aux, ..Self::base(kind) }, payload: Bytes::new() }
    }

    /// A request's settings: opaque bytes for the tail's executor (`StageExecutor::set_params`).
    pub fn params(epoch: u32, request: u64, payload: Bytes) -> Frame {
        let mut f = Self::ctrl(Kind::Params, epoch, request, 0);
        f.header.payload_len = payload.len() as u32;
        f.payload = payload;
        f
    }

    /// The draft model's guesses for `request`'s next batch (at `pos`).
    pub fn draft(epoch: u32, request: u64, pos: u32, guesses: &[u32]) -> Frame {
        let payload: Bytes = guesses.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>().into();
        let mut f = Self::ctrl(Kind::Draft, epoch, request, 0);
        f.header.pos = pos;
        f.header.n_tokens = guesses.len() as u32;
        f.header.payload_len = payload.len() as u32;
        f.payload = payload;
        f
    }

    /// Several words for `request` (a checked batch), the first at `pos`.
    pub fn tokens(epoch: u32, request: u64, pos: u32, ids: &[u32], eos: bool) -> Frame {
        let payload: Bytes = ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>().into();
        Frame {
            header: Header { epoch, request, pos, n_tokens: ids.len() as u32, flags: if eos { FLAG_EOS } else { 0 }, payload_len: payload.len() as u32, ..Self::base(Kind::Tokens) },
            payload,
        }
    }

    /// An embedding model's vector for `request`.
    pub fn vector(epoch: u32, request: u64, v: &[f32]) -> Frame {
        let payload: Bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().into();
        Frame { header: Header { epoch, request, n_tokens: v.len() as u32, payload_len: payload.len() as u32, ..Self::base(Kind::Vector) }, payload }
    }

    /// The f32 values a Vector frame carries.
    pub fn floats(&self) -> Vec<f32> {
        self.payload.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// The u32 token ids a Draft or Tokens frame carries.
    pub fn ids(&self) -> Vec<u32> {
        self.payload.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    pub fn token(epoch: u32, request: u64, pos: u32, id: u32, eos: bool) -> Frame {
        Frame {
            header: Header { epoch, request, pos, n_tokens: 1, aux: id, flags: if eos { FLAG_EOS } else { 0 }, ..Self::base(Kind::Token) },
            payload: Bytes::new(),
        }
    }

    /// A per-request failure, sent in place of the request's activations or token.
    pub fn failed(epoch: u32, request: u64, pos: u32, msg: &str) -> Frame {
        let mut end = msg.len().min(MAX_FAIL_MSG);
        while !msg.is_char_boundary(end) {
            end -= 1;
        }
        let payload = Bytes::copy_from_slice(&msg.as_bytes()[..end]);
        Frame {
            header: Header { epoch, request, pos, flags: FLAG_FAILED, payload_len: payload.len() as u32, ..Self::base(Kind::Token) },
            payload,
        }
    }

    pub fn is_failure(&self) -> bool {
        self.header.kind == Kind::Token && self.header.flags & FLAG_FAILED != 0
    }

    pub fn failure_message(&self) -> String {
        String::from_utf8_lossy(&self.payload).into_owned()
    }

    pub fn acts(epoch: u32, request: u64, pos: u32, a: &Acts) -> Frame {
        Frame {
            header: Header {
                epoch,
                request,
                pos,
                n_tokens: a.n_tokens,
                dtype: a.dtype,
                aux: a.scale.to_bits(),
                payload_len: a.data.len() as u32,
                ..Self::base(Kind::Activations)
            },
            payload: a.data.clone(),
        }
    }

    pub fn into_acts(self) -> Acts {
        Acts { dtype: self.header.dtype, scale: f32::from_bits(self.header.aux), n_tokens: self.header.n_tokens, data: self.payload }
    }
}

pub fn encode_header(h: &Header) -> [u8; HEADER_LEN] {
    let mut b = [0u8; HEADER_LEN];
    b[0..4].copy_from_slice(&MAGIC);
    b[4] = WIRE_VERSION;
    b[5] = h.kind as u8;
    b[6] = h.dtype as u8;
    b[8..12].copy_from_slice(&h.epoch.to_le_bytes());
    b[12..20].copy_from_slice(&h.request.to_le_bytes());
    b[20..24].copy_from_slice(&h.pos.to_le_bytes());
    b[24..28].copy_from_slice(&h.n_tokens.to_le_bytes());
    b[28..32].copy_from_slice(&h.aux.to_le_bytes());
    b[32..36].copy_from_slice(&h.payload_len.to_le_bytes());
    b[36..40].copy_from_slice(&h.flags.to_le_bytes());
    b
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

pub fn decode_header(b: &[u8; HEADER_LEN]) -> io::Result<Header> {
    if b[0..4] != MAGIC {
        return Err(bad("bad magic"));
    }
    if b[4] != WIRE_VERSION {
        return Err(bad("unsupported wire version"));
    }
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let payload_len = u32_at(32);
    if payload_len > MAX_PAYLOAD {
        return Err(bad("payload too large"));
    }
    Ok(Header {
        kind: Kind::from_u8(b[5]).ok_or_else(|| bad("unknown kind"))?,
        dtype: DType::from_u8(b[6]).ok_or_else(|| bad("unknown dtype"))?,
        epoch: u32_at(8),
        request: u64::from_le_bytes(b[12..20].try_into().unwrap()),
        pos: u32_at(20),
        n_tokens: u32_at(24),
        aux: u32_at(28),
        payload_len,
        flags: u32_at(36),
    })
}

pub async fn write_frame<W: AsyncWrite + Unpin>(w: &mut W, f: &Frame) -> io::Result<()> {
    let mut h = f.header;
    h.payload_len = f.payload.len() as u32;
    w.write_all(&encode_header(&h)).await?;
    if !f.payload.is_empty() {
        w.write_all(&f.payload).await?;
    }
    Ok(())
}

pub async fn read_frame<R: AsyncRead + Unpin>(r: &mut R) -> io::Result<Frame> {
    let mut hb = [0u8; HEADER_LEN];
    r.read_exact(&mut hb).await?;
    let header = decode_header(&hb)?;
    let mut body = vec![0u8; header.payload_len as usize];
    r.read_exact(&mut body).await?;
    Ok(Frame { header, payload: Bytes::from(body) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn roundtrip_all_kinds() {
        let a = Acts { dtype: DType::I8, scale: 0.25, n_tokens: 3, data: Bytes::from(vec![1u8, 2, 3, 4]) };
        let frames = vec![
            Frame::ctrl(Kind::Hello, 7, 99, 2),
            Frame::acts(7, 5, 40, &a),
            Frame::token(7, 5, 43, 1234, true),
            Frame::ctrl(Kind::Cancel, 7, 5, 0),
            Frame::ctrl(Kind::Credit, 0, 0, 4),
            Frame::failed(7, 5, 44, "stage 1: context full"),
        ];
        let (mut w, mut r) = tokio::io::duplex(1024);
        for f in &frames {
            write_frame(&mut w, f).await.unwrap();
        }
        for f in &frames {
            let got = read_frame(&mut r).await.unwrap();
            assert_eq!(got.header.kind, f.header.kind);
            assert_eq!(got.header.request, f.header.request);
            assert_eq!(got.header.aux, f.header.aux);
            assert_eq!(got.payload, f.payload);
        }
        let f = Frame::failed(1, 1, 0, "boom");
        assert!(f.is_failure() && f.failure_message() == "boom");
        assert!(!Frame::token(1, 1, 0, 3, true).is_failure());
        // Long messages are cut at a char boundary, never mid-codepoint.
        let long = "é".repeat(MAX_FAIL_MSG);
        let f = Frame::failed(1, 1, 0, &long);
        assert!(f.payload.len() <= MAX_FAIL_MSG && f.failure_message().chars().all(|c| c == 'é'));
        let back = Frame::acts(1, 1, 0, &a);
        assert_eq!(back.into_acts(), a);
    }

    #[test]
    fn header_is_40_bytes_and_validated() {
        let h = Frame::token(1, 2, 3, 4, false).header;
        let mut b = encode_header(&h);
        assert_eq!(decode_header(&b).unwrap(), Header { payload_len: 0, ..h });
        b[0] = b'X';
        assert!(decode_header(&b).is_err());
        let mut b = encode_header(&h);
        b[4] = 9;
        assert!(decode_header(&b).is_err());
        let mut b = encode_header(&h);
        b[5] = 77;
        assert!(decode_header(&b).is_err());
        let mut b = encode_header(&h);
        b[32..36].copy_from_slice(&(MAX_PAYLOAD + 1).to_le_bytes());
        assert!(decode_header(&b).is_err());
    }
}
