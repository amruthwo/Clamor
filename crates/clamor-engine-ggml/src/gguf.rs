//! Minimal GGUF reader built on ggml's own parser (no tensor data loaded).
use crate::{cstr, sys, Error, Result};
use std::ffi::CString;

/// A GGUF holding a subset of another GGUF's tensors (see [`GgufFile::plan_slice`]).
#[derive(Debug, Clone)]
pub struct SlicePlan {
    /// Header: metadata and tensor descriptions, padded to the alignment.
    pub header: Vec<u8>,
    parts: Vec<SlicePart>,
    align: u64,
    /// Exact size of the slice file.
    pub total_len: u64,
}

#[derive(Debug, Clone)]
struct SlicePart {
    src_offset: u64,
    nbytes: u64,
}

impl SlicePlan {
    /// Write the slice: the header, then each tensor's bytes copied from `src` (the file the
    /// plan was made from), each padded to the alignment as the header describes.
    pub fn write_to<R: std::io::Read + std::io::Seek, W: std::io::Write>(&self, src: &mut R, out: &mut W) -> std::io::Result<()> {
        self.write_range(src, out, 0, self.total_len)
    }

    /// Write bytes `start..start + len` of the slice (a download in several pieces at once).
    pub fn write_range<R: std::io::Read + std::io::Seek, W: std::io::Write>(&self, src: &mut R, out: &mut W, start: u64, len: u64) -> std::io::Result<()> {
        let end = start.saturating_add(len).min(self.total_len);
        if start >= end {
            return Ok(());
        }
        // The slice is a run of segments: the header, then each tensor's bytes and its padding.
        // Write the part of each that falls in the range.
        let mut at = 0u64;
        let header_end = self.header.len() as u64;
        if start < header_end {
            out.write_all(&self.header[start as usize..end.min(header_end) as usize])?;
        }
        at += header_end;
        let mut buf = vec![0u8; 1 << 20];
        for p in &self.parts {
            if at >= end {
                break;
            }
            let data_end = at + p.nbytes;
            let lo = start.max(at);
            let hi = end.min(data_end);
            if lo < hi {
                src.seek(std::io::SeekFrom::Start(p.src_offset + (lo - at)))?;
                let mut left = hi - lo;
                while left > 0 {
                    let n = left.min(buf.len() as u64) as usize;
                    src.read_exact(&mut buf[..n])?;
                    out.write_all(&buf[..n])?;
                    left -= n as u64;
                }
            }
            let pad_end = at + p.nbytes.div_ceil(self.align) * self.align;
            let (lo, hi) = (start.max(data_end), end.min(pad_end));
            if lo < hi {
                out.write_all(&vec![0u8; (hi - lo) as usize])?;
            }
            at = pad_end;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub n_bytes: u64,
    pub offset: u64,
}

pub struct GgufFile {
    ctx: *mut sys::gguf_context,
    /// Tensor shapes and types only (no data), owned by us.
    meta: *mut sys::ggml_context,
}
impl Drop for GgufFile {
    fn drop(&mut self) {
        unsafe {
            sys::gguf_free(self.ctx);
            if !self.meta.is_null() {
                sys::ggml_free(self.meta);
            }
        }
    }
}

impl GgufFile {
    pub fn open(path: &str) -> Result<Self> {
        let c = CString::new(path).map_err(|e| Error::Gguf(e.to_string()))?;
        let mut meta: *mut sys::ggml_context = std::ptr::null_mut();
        let params = sys::gguf_init_params { no_alloc: true, ctx: &mut meta };
        let ctx = unsafe { sys::gguf_init_from_file(c.as_ptr(), params) };
        if ctx.is_null() {
            return Err(Error::Gguf(format!("cannot parse {path}")));
        }
        Ok(Self { ctx, meta })
    }

    /// Same as `open`; kept as the explicit name for callers that need tensor shapes.
    pub fn open_with_meta(path: &str) -> Result<Self> {
        Self::open(path)
    }

    /// The shape/type-only tensor for `name` (data pointer is null).
    pub(crate) fn meta_tensor(&self, name: &str) -> Option<*mut sys::ggml_tensor> {
        let c = CString::new(name).ok()?;
        let t = unsafe { sys::ggml_get_tensor(self.meta, c.as_ptr()) };
        (!t.is_null()).then_some(t)
    }

    /// ggml shape (`ne`, innermost first) of tensor `name`.
    pub fn tensor_ne(&self, name: &str) -> Option<[i64; 4]> {
        self.meta_tensor(name).map(|t| unsafe { (*t).ne })
    }

    /// Where tensor data starts: the header's size, including padding.
    pub fn data_offset(&self) -> u64 {
        unsafe { sys::gguf_get_data_offset(self.ctx) as u64 }
    }

    /// Number of tensors described in the header.
    pub fn n_tensors(&self) -> usize {
        unsafe { sys::gguf_get_n_tensors(self.ctx) as usize }
    }

    /// Plan a smaller GGUF holding all of this file's metadata but only the tensors `names`
    /// (in that order). `extra_u32` adds or overrides u32 keys. Write it with
    /// [`SlicePlan::write_to`]; the data is copied straight from this file.
    pub fn plan_slice(&self, names: &[String], extra_u32: &[(&str, u32)]) -> Result<SlicePlan> {
        unsafe {
            let out = sys::gguf_init_empty();
            if out.is_null() {
                return Err(Error::Gguf("gguf_init_empty failed".into()));
            }
            struct Ctx(*mut sys::gguf_context);
            impl Drop for Ctx {
                fn drop(&mut self) {
                    unsafe { sys::gguf_free(self.0) }
                }
            }
            let out = Ctx(out);
            sys::gguf_set_kv(out.0, self.ctx);
            // Copying general.alignment only copies the value: ggml lays tensors out with the
            // alignment it read at load time (the default, for a new context), so a source with
            // a custom alignment would get a header that disagrees with its own data layout.
            // Slices always use the default alignment instead.
            let key = CString::new("general.alignment").unwrap();
            sys::gguf_remove_key(out.0, key.as_ptr());
            for (k, v) in extra_u32 {
                let c = CString::new(*k).map_err(|e| Error::Gguf(e.to_string()))?;
                sys::gguf_set_val_u32(out.0, c.as_ptr(), *v);
            }
            let mut parts = Vec::with_capacity(names.len());
            let mut seen = std::collections::HashSet::new();
            for n in names {
                // ggml aborts the process on a duplicate name; refuse it here instead.
                if !seen.insert(n.as_str()) {
                    return Err(Error::Gguf(format!("tensor {n} listed twice")));
                }
                let t = self.meta_tensor(n).ok_or_else(|| Error::Gguf(format!("missing tensor {n}")))?;
                sys::gguf_add_tensor(out.0, t);
                let nbytes = sys::ggml_nbytes(t) as u64;
                parts.push(SlicePart { src_offset: self.tensor_file_offset(n).unwrap(), nbytes });
            }
            let mut header = vec![0u8; sys::gguf_get_meta_size(out.0)];
            sys::gguf_get_meta_data(out.0, header.as_mut_ptr().cast());
            let align = sys::gguf_get_alignment(out.0) as u64;
            let data: u64 = parts.iter().map(|p| p.nbytes.div_ceil(align) * align).sum();
            Ok(SlicePlan { total_len: header.len() as u64 + data, header, parts, align })
        }
    }

    /// Absolute byte offset of tensor `name`'s data in the file.
    pub fn tensor_file_offset(&self, name: &str) -> Option<u64> {
        let c = CString::new(name).ok()?;
        let id = unsafe { sys::gguf_find_tensor(self.ctx, c.as_ptr()) };
        (id >= 0).then(|| unsafe { (sys::gguf_get_data_offset(self.ctx) + sys::gguf_get_tensor_offset(self.ctx, id)) as u64 })
    }

    fn key(&self, key: &str) -> Option<i64> {
        let c = CString::new(key).ok()?;
        let id = unsafe { sys::gguf_find_key(self.ctx, c.as_ptr()) };
        (id >= 0).then_some(id)
    }

    fn kv_type(&self, id: i64) -> sys::gguf_type {
        unsafe { sys::gguf_get_kv_type(self.ctx, id) }
    }

    // ggml aborts the process on a type mismatch, so every accessor checks the type first and
    // returns None for the wrong one.

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        let i = self.key(key)?;
        match self.kv_type(i) {
            sys::gguf_type::GGUF_TYPE_UINT32 => Some(unsafe { sys::gguf_get_val_u32(self.ctx, i) }),
            sys::gguf_type::GGUF_TYPE_INT32 => u32::try_from(unsafe { sys::gguf_get_val_i32(self.ctx, i) }).ok(),
            _ => None,
        }
    }
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        let i = self.key(key)?;
        (self.kv_type(i) == sys::gguf_type::GGUF_TYPE_FLOAT32).then(|| unsafe { sys::gguf_get_val_f32(self.ctx, i) })
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        let i = self.key(key)?;
        (self.kv_type(i) == sys::gguf_type::GGUF_TYPE_BOOL).then(|| unsafe { sys::gguf_get_val_bool(self.ctx, i) })
    }
    pub fn get_str(&self, key: &str) -> Option<String> {
        let i = self.key(key)?;
        (self.kv_type(i) == sys::gguf_type::GGUF_TYPE_STRING).then(|| cstr(unsafe { sys::gguf_get_val_str(self.ctx, i) }))
    }

    fn arr(&self, key: &str, elem: sys::gguf_type) -> Option<(i64, usize)> {
        let i = self.key(key)?;
        if self.kv_type(i) != sys::gguf_type::GGUF_TYPE_ARRAY || unsafe { sys::gguf_get_arr_type(self.ctx, i) } != elem {
            return None;
        }
        Some((i, unsafe { sys::gguf_get_arr_n(self.ctx, i) }))
    }
    /// A string array, e.g. `tokenizer.ggml.tokens`. Strings are raw bytes in GGUF; invalid
    /// UTF-8 is replaced.
    pub fn get_arr_str(&self, key: &str) -> Option<Vec<String>> {
        let (i, n) = self.arr(key, sys::gguf_type::GGUF_TYPE_STRING)?;
        Some((0..n).map(|k| cstr(unsafe { sys::gguf_get_arr_str(self.ctx, i, k) })).collect())
    }
    /// A float32 array, e.g. `tokenizer.ggml.scores` (SentencePiece).
    pub fn get_arr_f32(&self, key: &str) -> Option<Vec<f32>> {
        let (i, n) = self.arr(key, sys::gguf_type::GGUF_TYPE_FLOAT32)?;
        let p = unsafe { sys::gguf_get_arr_data(self.ctx, i) } as *const f32;
        Some(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }
    /// An int32 array, e.g. `tokenizer.ggml.token_type`.
    pub fn get_arr_i32(&self, key: &str) -> Option<Vec<i32>> {
        let (i, n) = self.arr(key, sys::gguf_type::GGUF_TYPE_INT32)?;
        let p = unsafe { sys::gguf_get_arr_data(self.ctx, i) } as *const i32;
        Some(unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
    }

    /// An unsigned (or non-negative signed) 32-bit array, e.g. Gemma 4's per-layer head counts.
    pub fn get_arr_u32(&self, key: &str) -> Option<Vec<u32>> {
        if let Some((i, n)) = self.arr(key, sys::gguf_type::GGUF_TYPE_UINT32) {
            let p = unsafe { sys::gguf_get_arr_data(self.ctx, i) } as *const u32;
            return Some(unsafe { std::slice::from_raw_parts(p, n) }.to_vec());
        }
        self.get_arr_i32(key).and_then(|v| v.into_iter().map(|x| u32::try_from(x).ok()).collect())
    }
    /// A 64-bit unsigned array (smaller integer types widen), e.g. Qwen4's hash constants.
    pub fn get_arr_u64(&self, key: &str) -> Option<Vec<u64>> {
        if let Some((i, n)) = self.arr(key, sys::gguf_type::GGUF_TYPE_UINT64) {
            let p = unsafe { sys::gguf_get_arr_data(self.ctx, i) } as *const u64;
            return Some(unsafe { std::slice::from_raw_parts(p, n) }.to_vec());
        }
        if let Some((i, n)) = self.arr(key, sys::gguf_type::GGUF_TYPE_INT64) {
            let p = unsafe { sys::gguf_get_arr_data(self.ctx, i) } as *const i64;
            return unsafe { std::slice::from_raw_parts(p, n) }.iter().map(|&x| u64::try_from(x).ok()).collect();
        }
        self.get_arr_u32(key).map(|v| v.into_iter().map(u64::from).collect())
    }
    /// A tensor's type, from the header.
    pub fn tensor_type(&self, name: &str) -> Option<sys::ggml_type> {
        self.meta_tensor(name).map(|t| unsafe { (*t).type_.clone() })
    }
    /// A boolean array, e.g. Gemma 4's sliding-window pattern.
    pub fn get_arr_bool(&self, key: &str) -> Option<Vec<bool>> {
        let (i, n) = self.arr(key, sys::gguf_type::GGUF_TYPE_BOOL)?;
        let p = unsafe { sys::gguf_get_arr_data(self.ctx, i) } as *const u8;
        Some(unsafe { std::slice::from_raw_parts(p, n) }.iter().map(|&b| b != 0).collect())
    }

    pub fn tensors(&self) -> Vec<GgufTensorInfo> {
        let n = unsafe { sys::gguf_get_n_tensors(self.ctx) };
        (0..n)
            .map(|i| unsafe {
                GgufTensorInfo {
                    name: cstr(sys::gguf_get_tensor_name(self.ctx, i)),
                    n_bytes: sys::gguf_get_tensor_size(self.ctx, i) as u64,
                    offset: sys::gguf_get_tensor_offset(self.ctx, i) as u64,
                }
            })
            .collect()
    }
}
