//! Pre-compiled `.ikv` K/V cartridges (`inky ikv pack`, `inky ikv inspect`, `inky serve --ikv-dir`):
//! - Zero-RoPE position-independent `Full`-attention K/V storage aligned to 4096-byte pages (`F_NOCACHE` `pread`)
//! - Canonical BOS sink-absorber prefix (`CANONICAL_SINK_PREFIX`) stripped at pack time so token-0 sink spikes vanish
//! - Exact Layer 3 `BlockKind::Full` slot layout (`[pass: 0..8][plane: 0..2][head: 0..8][ib: 0..64][HD * kvb]`)
//!   for both `kvb = 2` (FP16) and `kvb = 1` (`--kv8`), plus trailing `<= 1,024`-token `Window` + `cs` tail
//! - FIPS 180-4 SHA-256 whole-file checksum + per-page SHA-256 digests for runtime `pread` corruption defense

use crate::blocks::{BlockKind, BLOCK, FULL_PASSES, HD, NKV, WINDOW_PASSES};
use crate::engine::{Engine, Lane, Span, EXT, NCH, N_SLOT};
use crate::serve::block_cache::stitch_hash_64;
use crate::spill::Sha256;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};

/// Fixed 8-byte file magic for `.ikv` cartridges.
pub const IKV_MAGIC: [u8; 8] = *b"INKYIKV1";
/// Binary `.ikv` format version.
pub const IKV_VERSION: u32 = 1;
/// Mandatory byte alignment for header and all payload sections (`F_NOCACHE` page alignment).
pub const IKV_ALIGN: u64 = 4096;
/// Flag bit indicating `CANONICAL_SINK_PREFIX` was prepended during prefill and stripped on write.
pub const IKV_FLAG_SINK_STRIPPED: u32 = 1 << 0;

const FIXED_HEADER_BYTES: usize = 192;
const SHA256_FIELD_OFF: usize = 160;
const MAX_SOURCE_NAME_BYTES: usize = 3800;
const MAX_CART_TOKENS: u64 = 1 << 20;

/// Canonical ~16-token BOS sink-absorber prefix stripped during `.ikv` packing.
/// Absorbs token-0 attention sink spikes and warms short-convolution state before file token 0.
pub const CANONICAL_SINK_PREFIX: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference files:\n";

static IKV_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

const SKIP_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    "venv",
    ".venv",
    ".git",
];

const BINARY_EXTS: &[&str] = &[
    "gguf", "ikv", "blk", "bin", "o", "a", "so", "dylib", "dll", "exe", "wasm", "png", "jpg",
    "jpeg", "gif", "webp", "ico", "bmp", "pdf", "zip", "tar", "gz", "bz2", "xz", "zst", "7z",
    "mp3", "mp4", "mov", "avi", "wav", "flac", "ttf", "otf", "woff", "woff2", "pyc", "class",
];

#[inline]
const fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

#[inline]
pub fn hex_sha256(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(target_os = "macos")]
fn set_nocache(file: &File) {
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn set_nocache(_file: &File) {}

#[derive(Debug)]
pub enum IkvError {
    Io(io::Error),
    BadFileType(String),
    Truncated { len: u64, min_expected: u64 },
    BadMagic([u8; 8]),
    UnsupportedVersion(u32),
    BosStripInvalid { flags: u32, sink_prefix_tokens: u32 },
    InvalidKvb(u32),
    KvbMismatch { expected: u32, got: u32 },
    ModelFingerprintMismatch { expected: u64, got: u64 },
    AlignmentInvalid { field: &'static str, value: u64 },
    IncompatibleGeometry(String),
    LayoutInvalid(String),
    TokenOutOfBounds { index: usize, token: u32, vocab: u32 },
    ChecksumMismatch { context: &'static str },
    NamespaceMismatch { expected: u64, got: u64 },
}

impl fmt::Display for IkvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadFileType(msg) => write!(f, "rule file_type: {msg}"),
            Self::Truncated { len, min_expected } => {
                write!(f, "rule file_bounds: truncated .ikv file ({len} bytes, expected at least {min_expected} bytes)")
            }
            Self::BadMagic(m) => write!(f, "rule magic: invalid .ikv magic {m:?} (expected INKYIKV1)"),
            Self::UnsupportedVersion(v) => {
                write!(f, "rule version: unsupported .ikv version {v} (expected {IKV_VERSION})")
            }
            Self::BosStripInvalid { flags, sink_prefix_tokens } => write!(
                f,
                "rule bos_strip: invalid flags=0x{flags:x} sink_prefix_tokens={sink_prefix_tokens} (expected IKV_FLAG_SINK_STRIPPED=0x1 and sink_prefix_tokens in 1..=1024)"
            ),
            Self::InvalidKvb(kvb) => write!(f, "rule kvb: invalid .ikv kvb {kvb} (expected 1 or 2)"),
            Self::KvbMismatch { expected, got } => {
                write!(f, "rule kvb_match: server expects kvb={expected}, cartridge has kvb={got}")
            }
            Self::ModelFingerprintMismatch { expected, got } => write!(
                f,
                "rule model_fingerprint: server model 0x{expected:016x}, cartridge 0x{got:016x}"
            ),
            Self::AlignmentInvalid { field, value } => {
                write!(f, "rule alignment_4096: {field} (0x{value:x}) is not {IKV_ALIGN}-byte aligned")
            }
            Self::IncompatibleGeometry(msg) => write!(f, "rule geometry: incompatible .ikv geometry ({msg})"),
            Self::LayoutInvalid(msg) => write!(f, "rule section_layout: {msg}"),
            Self::TokenOutOfBounds { index, token, vocab } => {
                write!(f, "rule token_bounds: token {token} at index {index} exceeds cartridge vocab {vocab}")
            }
            Self::ChecksumMismatch { context } => write!(f, "rule sha256: SHA-256 checksum mismatch ({context})"),
            Self::NamespaceMismatch { expected, got } => {
                write!(f, "rule namespace: .ikv cartridge requires namespace {expected}, got {got}")
            }
        }
    }
}

impl From<io::Error> for IkvError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IkvHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub kvb: u32,
    pub model_vocab: u32,
    pub model_fingerprint: u64,
    pub n_tokens: u64,
    pub swa_tail_len: u32,
    pub n_full_slots: u32,
    pub n_swa_slots: u32,
    pub nkv: u32,
    pub hd: u32,
    pub page_toks: u32,
    pub tokens_off: u64,
    pub tokens_len: u64,
    pub page_hashes_off: u64,
    pub page_hashes_len: u64,
    pub full_pages_off: u64,
    pub full_pages_len: u64,
    pub swa_tail_off: u64,
    pub swa_tail_len_bytes: u64,
    pub cs_tail_off: u64,
    pub cs_tail_len: u64,
    pub total_file_bytes: u64,
    pub source_name_len: u32,
    pub sink_prefix_tokens: u32,
    pub file_sha256: [u8; 32],
    pub source_name: String,
}

impl IkvHeader {
    #[inline]
    pub fn n_pages(&self) -> usize {
        (self.n_tokens as usize).div_ceil(BLOCK)
    }

    #[inline]
    pub fn full_page_stride(&self) -> Result<usize, IkvError> {
        let s = BlockKind::Full.stride_bytes(self.kvb).map_err(|_| IkvError::InvalidKvb(self.kvb))?;
        Ok(s as usize)
    }

    pub fn serialize_page(&self) -> Vec<u8> {
        let name_bytes = self.source_name.as_bytes();
        let name_len = name_bytes.len().min(MAX_SOURCE_NAME_BYTES);
        let page_len = align_up((FIXED_HEADER_BYTES + name_len) as u64, IKV_ALIGN) as usize;
        let mut buf = vec![0u8; page_len];
        let mut o = 0usize;
        let mut put = |o: &mut usize, bytes: &[u8]| {
            buf[*o..*o + bytes.len()].copy_from_slice(bytes);
            *o += bytes.len();
        };
        put(&mut o, &self.magic);
        put(&mut o, &self.version.to_le_bytes());
        put(&mut o, &self.flags.to_le_bytes());
        put(&mut o, &self.kvb.to_le_bytes());
        put(&mut o, &self.model_vocab.to_le_bytes());
        put(&mut o, &self.model_fingerprint.to_le_bytes());
        put(&mut o, &self.n_tokens.to_le_bytes());
        put(&mut o, &self.swa_tail_len.to_le_bytes());
        put(&mut o, &self.n_full_slots.to_le_bytes());
        put(&mut o, &self.n_swa_slots.to_le_bytes());
        put(&mut o, &self.nkv.to_le_bytes());
        put(&mut o, &self.hd.to_le_bytes());
        put(&mut o, &self.page_toks.to_le_bytes());
        put(&mut o, &self.tokens_off.to_le_bytes());
        put(&mut o, &self.tokens_len.to_le_bytes());
        put(&mut o, &self.page_hashes_off.to_le_bytes());
        put(&mut o, &self.page_hashes_len.to_le_bytes());
        put(&mut o, &self.full_pages_off.to_le_bytes());
        put(&mut o, &self.full_pages_len.to_le_bytes());
        put(&mut o, &self.swa_tail_off.to_le_bytes());
        put(&mut o, &self.swa_tail_len_bytes.to_le_bytes());
        put(&mut o, &self.cs_tail_off.to_le_bytes());
        put(&mut o, &self.cs_tail_len.to_le_bytes());
        put(&mut o, &self.total_file_bytes.to_le_bytes());
        put(&mut o, &(name_len as u32).to_le_bytes());
        put(&mut o, &self.sink_prefix_tokens.to_le_bytes());
        debug_assert_eq!(o, SHA256_FIELD_OFF);
        put(&mut o, &self.file_sha256);
        debug_assert_eq!(o, FIXED_HEADER_BYTES);
        put(&mut o, &name_bytes[..name_len]);
        buf
    }

    pub fn deserialize(page: &[u8], actual_file_bytes: u64) -> Result<Self, IkvError> {
        if (page.len() as u64) < IKV_ALIGN {
            return Err(IkvError::Truncated { len: page.len() as u64, min_expected: IKV_ALIGN });
        }
        let mut o = 0usize;
        let rd_u32 = |o: &mut usize| -> u32 {
            let v = u32::from_le_bytes(page[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let rd_u64 = |o: &mut usize| -> u64 {
            let v = u64::from_le_bytes(page[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&page[0..8]);
        o += 8;
        if magic != IKV_MAGIC {
            return Err(IkvError::BadMagic(magic));
        }
        let version = rd_u32(&mut o);
        if version != IKV_VERSION {
            return Err(IkvError::UnsupportedVersion(version));
        }
        let flags = rd_u32(&mut o);
        let kvb = rd_u32(&mut o);
        if kvb != 1 && kvb != 2 {
            return Err(IkvError::InvalidKvb(kvb));
        }
        let model_vocab = rd_u32(&mut o);
        let model_fingerprint = rd_u64(&mut o);
        let n_tokens = rd_u64(&mut o);
        let swa_tail_len = rd_u32(&mut o);
        let n_full_slots = rd_u32(&mut o);
        let n_swa_slots = rd_u32(&mut o);
        let nkv = rd_u32(&mut o);
        let hd = rd_u32(&mut o);
        let page_toks = rd_u32(&mut o);
        let tokens_off = rd_u64(&mut o);
        let tokens_len = rd_u64(&mut o);
        let page_hashes_off = rd_u64(&mut o);
        let page_hashes_len = rd_u64(&mut o);
        let full_pages_off = rd_u64(&mut o);
        let full_pages_len = rd_u64(&mut o);
        let swa_tail_off = rd_u64(&mut o);
        let swa_tail_len_bytes = rd_u64(&mut o);
        let cs_tail_off = rd_u64(&mut o);
        let cs_tail_len = rd_u64(&mut o);
        let total_file_bytes = rd_u64(&mut o);
        let source_name_len = rd_u32(&mut o);
        let sink_prefix_tokens = rd_u32(&mut o);
        debug_assert_eq!(o, SHA256_FIELD_OFF);
        let mut file_sha256 = [0u8; 32];
        file_sha256.copy_from_slice(&page[o..o + 32]);
        o += 32;
        debug_assert_eq!(o, FIXED_HEADER_BYTES);

        if flags != IKV_FLAG_SINK_STRIPPED || !(1..=1024).contains(&sink_prefix_tokens) {
            return Err(IkvError::BosStripInvalid { flags, sink_prefix_tokens });
        }
        if n_full_slots as usize != FULL_PASSES
            || n_swa_slots as usize != WINDOW_PASSES
            || nkv as usize != NKV
            || hd as usize != HD
            || page_toks as usize != BLOCK
        {
            return Err(IkvError::IncompatibleGeometry(format!(
                "full={n_full_slots} swa={n_swa_slots} nkv={nkv} hd={hd} page_toks={page_toks}"
            )));
        }
        if n_tokens == 0 || n_tokens > MAX_CART_TOKENS {
            return Err(IkvError::LayoutInvalid(format!("invalid n_tokens={n_tokens}")));
        }
        if model_vocab == 0 || model_vocab > 1_048_576 {
            return Err(IkvError::LayoutInvalid(format!("invalid model_vocab={model_vocab}")));
        }
        let expected_swa_tail = (n_tokens as usize).min(EXT) as u32;
        if swa_tail_len != expected_swa_tail {
            return Err(IkvError::LayoutInvalid(format!(
                "swa_tail_len={swa_tail_len} != expected {expected_swa_tail}"
            )));
        }
        if source_name_len as usize > MAX_SOURCE_NAME_BYTES {
            return Err(IkvError::LayoutInvalid(format!("source_name_len {source_name_len} exceeds max")));
        }
        let name_end = FIXED_HEADER_BYTES + source_name_len as usize;
        if name_end > page.len() {
            return Err(IkvError::LayoutInvalid("source_name extends past header page".into()));
        }
        let source_name = std::str::from_utf8(&page[FIXED_HEADER_BYTES..name_end])
            .map_err(|_| IkvError::LayoutInvalid("source_name is not valid UTF-8".into()))?
            .to_string();

        // Validate 4096-byte alignment and exact non-overlapping section sizes.
        let hdr_end = align_up(name_end as u64, IKV_ALIGN);
        let pad_check_end = page.len().min(hdr_end as usize);
        if page[name_end..pad_check_end].iter().any(|&b| b != 0) {
            return Err(IkvError::LayoutInvalid("non-zero header padding bytes".into()));
        }
        let n_pages = n_tokens.div_ceil(BLOCK as u64);
        let full_stride = BlockKind::Full.stride_bytes(kvb).map_err(|_| IkvError::InvalidKvb(kvb))?;
        let expected_tokens_len = n_tokens
            .checked_mul(4)
            .ok_or_else(|| IkvError::LayoutInvalid("tokens_len overflow".into()))?;
        let expected_hashes_len = n_pages
            .checked_mul(32)
            .ok_or_else(|| IkvError::LayoutInvalid("page_hashes_len overflow".into()))?;
        let expected_full_len = n_pages
            .checked_mul(full_stride)
            .ok_or_else(|| IkvError::LayoutInvalid("full_pages_len overflow".into()))?;
        let expected_swa_bytes = (WINDOW_PASSES as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(NKV as u64))
            .and_then(|v| v.checked_mul(u64::from(swa_tail_len)))
            .and_then(|v| v.checked_mul(HD as u64))
            .and_then(|v| v.checked_mul(u64::from(kvb)))
            .ok_or_else(|| IkvError::LayoutInvalid("swa_tail_len_bytes overflow".into()))?;
        let expected_cs_bytes = (N_SLOT * NCH * 3 * 4) as u64;

        for (field, off) in [
            ("tokens_off", tokens_off),
            ("page_hashes_off", page_hashes_off),
            ("full_pages_off", full_pages_off),
            ("swa_tail_off", swa_tail_off),
            ("cs_tail_off", cs_tail_off),
            ("total_file_bytes", total_file_bytes),
        ] {
            if off % IKV_ALIGN != 0 {
                return Err(IkvError::AlignmentInvalid { field, value: off });
            }
        }
        if tokens_off != hdr_end
            || tokens_len != expected_tokens_len
            || page_hashes_off != align_up(tokens_off + tokens_len, IKV_ALIGN)
            || page_hashes_len != expected_hashes_len
            || full_pages_off != align_up(page_hashes_off + page_hashes_len, IKV_ALIGN)
            || full_pages_len != expected_full_len
            || swa_tail_off != align_up(full_pages_off + full_pages_len, IKV_ALIGN)
            || swa_tail_len_bytes != expected_swa_bytes
            || cs_tail_off != align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN)
            || cs_tail_len != expected_cs_bytes
            || total_file_bytes != align_up(cs_tail_off + cs_tail_len, IKV_ALIGN)
        {
            return Err(IkvError::LayoutInvalid("section offsets or byte lengths do not match canonical 4096-aligned layout".into()));
        }
        if actual_file_bytes < total_file_bytes {
            return Err(IkvError::Truncated { len: actual_file_bytes, min_expected: total_file_bytes });
        }
        if actual_file_bytes != total_file_bytes {
            return Err(IkvError::LayoutInvalid(format!(
                "file size {actual_file_bytes} != header total_file_bytes {total_file_bytes}"
            )));
        }

        Ok(Self {
            magic,
            version,
            flags,
            kvb,
            model_vocab,
            model_fingerprint,
            n_tokens,
            swa_tail_len,
            n_full_slots,
            n_swa_slots,
            nkv,
            hd,
            page_toks,
            tokens_off,
            tokens_len,
            page_hashes_off,
            page_hashes_len,
            full_pages_off,
            full_pages_len,
            swa_tail_off,
            swa_tail_len_bytes,
            cs_tail_off,
            cs_tail_len,
            total_file_bytes,
            source_name_len,
            sink_prefix_tokens,
            file_sha256,
            source_name,
        })
    }
}

/// Copy `count` (`1..=64`) token rows across all `8 * 2 * 8 = 128` `(pass, plane, head)` slices
/// between two `BlockKind::Full` slot-layout buffers (`[pass][plane][head][ib: 0..64][HD * kvb]`).
pub fn copy_full_block_rows(
    src_slot: &[u8],
    src_ib: usize,
    dst_slot: &mut [u8],
    dst_ib: usize,
    count: usize,
    kvb: u32,
) {
    if count == 0 {
        return;
    }
    assert!(kvb == 1 || kvb == 2, "invalid kvb {kvb}");
    assert!(src_ib + count <= BLOCK && dst_ib + count <= BLOCK, "in-block slice out of range");
    let row = HD * (kvb as usize);
    let head_bytes = BLOCK * row;
    let total_heads = FULL_PASSES * 2 * NKV;
    assert_eq!(src_slot.len(), total_heads * head_bytes);
    assert_eq!(dst_slot.len(), total_heads * head_bytes);
    if src_ib == 0 && dst_ib == 0 && count == BLOCK {
        dst_slot.copy_from_slice(src_slot);
        return;
    }
    let copy_len = count * row;
    let src_in_head = src_ib * row;
    let dst_in_head = dst_ib * row;
    for h in 0..total_heads {
        let base = h * head_bytes;
        dst_slot[base + dst_in_head..base + dst_in_head + copy_len]
            .copy_from_slice(&src_slot[base + src_in_head..base + src_in_head + copy_len]);
    }
}

/// Stream-verify the whole-file SHA-256 and per-page `Full` digests of an open `.ikv` file.
fn verify_ikv_file_integrity(file: &File, header: &IkvHeader) -> Result<(Vec<u32>, Vec<[u8; 32]>), IkvError> {
    let hdr_bytes = header.tokens_off as usize;
    let mut hdr_buf = vec![0u8; hdr_bytes];
    file.read_exact_at(&mut hdr_buf, 0)?;
    // Zero out the stored `file_sha256` field before hashing.
    hdr_buf[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].fill(0);

    let mut whole_hasher = Sha256::new();
    whole_hasher.update(&hdr_buf);

    let mut pos = header.tokens_off;
    let mut io_buf = vec![0u8; 2 * 1024 * 1024];
    while pos < header.total_file_bytes {
        let chunk = ((header.total_file_bytes - pos) as usize).min(io_buf.len());
        file.read_exact_at(&mut io_buf[..chunk], pos)?;
        whole_hasher.update(&io_buf[..chunk]);
        pos += chunk as u64;
    }
    let computed_whole = whole_hasher.finalize();
    if !ct_eq_32(&computed_whole, &header.file_sha256) {
        return Err(IkvError::ChecksumMismatch { context: "file_sha256" });
    }

    // Verify every inter-section alignment padding span is strictly zeroed.
    let mut pad_buf = [0u8; 4096];
    for (pad_name, lo, hi) in [
        ("tokens_pad", header.tokens_off + header.tokens_len, header.page_hashes_off),
        ("page_hashes_pad", header.page_hashes_off + header.page_hashes_len, header.full_pages_off),
        ("full_pages_pad", header.full_pages_off + header.full_pages_len, header.swa_tail_off),
        ("swa_tail_pad", header.swa_tail_off + header.swa_tail_len_bytes, header.cs_tail_off),
        ("cs_tail_pad", header.cs_tail_off + header.cs_tail_len, header.total_file_bytes),
    ] {
        let mut cur = lo;
        while cur < hi {
            let n = ((hi - cur) as usize).min(pad_buf.len());
            file.read_exact_at(&mut pad_buf[..n], cur)?;
            if pad_buf[..n].iter().any(|&b| b != 0) {
                return Err(IkvError::LayoutInvalid(format!("non-zero padding bytes in {pad_name}")));
            }
            cur += n as u64;
        }
    }

    // Read & validate tokens.
    let mut tok_bytes = vec![0u8; header.tokens_len as usize];
    file.read_exact_at(&mut tok_bytes, header.tokens_off)?;
    let n_tokens = header.n_tokens as usize;
    let mut tokens = Vec::with_capacity(n_tokens);
    for (idx, chunk) in tok_bytes.as_chunks::<4>().0.iter().enumerate() {
        let t = u32::from_le_bytes(*chunk);
        if t >= header.model_vocab {
            return Err(IkvError::TokenOutOfBounds { index: idx, token: t, vocab: header.model_vocab });
        }
        tokens.push(t);
    }

    // Read & validate per-page SHA-256 digests against actual Full pages.
    let n_pages = header.n_pages();
    let mut raw_hashes = vec![0u8; n_pages * 32];
    file.read_exact_at(&mut raw_hashes, header.page_hashes_off)?;
    let page_hashes: Vec<[u8; 32]> = raw_hashes.as_chunks::<32>().0.to_vec();

    let page_stride = header.full_page_stride()?;
    let mut page_buf = vec![0u8; page_stride];
    for (p, expected_ph) in page_hashes.iter().enumerate() {
        let off = header.full_pages_off + (p as u64) * (page_stride as u64);
        file.read_exact_at(&mut page_buf, off)?;
        let mut ph = Sha256::new();
        ph.update(&page_buf);
        let got = ph.finalize();
        if !ct_eq_32(&got, expected_ph) {
            return Err(IkvError::ChecksumMismatch { context: "full_page_sha256" });
        }
    }

    Ok((tokens, page_hashes))
}

/// Validated, mounted `.ikv` cartridge backed by an `F_NOCACHE` file descriptor.
/// Holds only lightweight token IDs and 32-byte page digests in RAM; `Full` K/V pages stay on SSD
/// and are read on demand via `F_NOCACHE` `pread` + per-page SHA-256 verification.
#[derive(Debug)]
pub struct MountedIkv {
    file: File,
    header: IkvHeader,
    tokens: Vec<u32>,
    page_hashes: Vec<[u8; 32]>,
}

impl MountedIkv {
    pub fn open_verified(
        path: &Path,
        expected_kvb: Option<u32>,
        expected_model_fp: Option<u64>,
    ) -> Result<Self, IkvError> {
        let sym_meta = fs::symlink_metadata(path)?;
        if sym_meta.file_type().is_symlink() {
            return Err(IkvError::BadFileType("refusing symlink .ikv file".into()));
        }
        if !sym_meta.is_file() {
            return Err(IkvError::BadFileType("path is not a regular file".into()));
        }
        let file = {
            let mut opts = OpenOptions::new();
            opts.read(true);
            #[cfg(unix)]
            {
                opts.custom_flags(libc::O_NOFOLLOW);
            }
            opts.open(path)?
        };
        set_nocache(&file);
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(IkvError::BadFileType("path is not a regular file".into()));
        }
        let file_len = meta.len();
        if file_len < IKV_ALIGN {
            return Err(IkvError::Truncated { len: file_len, min_expected: IKV_ALIGN });
        }
        let mut hdr_page = vec![0u8; IKV_ALIGN as usize];
        file.read_exact_at(&mut hdr_page, 0)?;
        let header = IkvHeader::deserialize(&hdr_page, file_len)?;
        if let Some(exp_kvb) = expected_kvb {
            if header.kvb != exp_kvb {
                return Err(IkvError::KvbMismatch { expected: exp_kvb, got: header.kvb });
            }
        }
        if let Some(exp_fp) = expected_model_fp {
            if header.model_fingerprint != exp_fp {
                return Err(IkvError::ModelFingerprintMismatch {
                    expected: exp_fp,
                    got: header.model_fingerprint,
                });
            }
        }
        let (tokens, page_hashes) = verify_ikv_file_integrity(&file, &header)?;
        Ok(Self {
            file,
            header,
            tokens,
            page_hashes,
        })
    }

    #[inline]
    pub fn header(&self) -> &IkvHeader {
        &self.header
    }

    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Read one 4096-aligned `BlockKind::Full` page via `F_NOCACHE` `pread` and verify its SHA-256 digest.
    pub fn read_verified_full_page(&self, page_idx: usize, dst: &mut [u8]) -> Result<(), IkvError> {
        let stride = self.header.full_page_stride()?;
        if page_idx >= self.page_hashes.len() || dst.len() != stride {
            return Err(IkvError::LayoutInvalid(format!(
                "invalid page read idx={page_idx}/{} dst_len={}/{stride}",
                self.page_hashes.len(),
                dst.len()
            )));
        }
        let off = self.header.full_pages_off + (page_idx as u64) * (stride as u64);
        self.file.read_exact_at(dst, off)?;
        let mut h = Sha256::new();
        h.update(dst);
        let got = h.finalize();
        if !ct_eq_32(&got, &self.page_hashes[page_idx]) {
            return Err(IkvError::ChecksumMismatch { context: "runtime_pread_page" });
        }
        Ok(())
    }

    /// Populate `dst_blocks` (`n_dst_blocks` contiguous `Full` slot buffers, covering `[src_start .. src_start + n_dst_blocks * 64)`)
    /// from this cartridge's verified `Full` pages at **any** aligned or unaligned `src_start`.
    /// Enforces `namespace == expected_namespace` and SHA-256-verifies EVERY required page BEFORE calling `write_block` on any slot.
    pub fn read_full_span_into_blocks(
        &self,
        namespace: u64,
        expected_namespace: u64,
        src_start: usize,
        n_dst_blocks: usize,
        mut write_block: impl FnMut(usize, &[u8]) -> Result<(), IkvError>,
    ) -> Result<(), IkvError> {
        if namespace != expected_namespace {
            return Err(IkvError::NamespaceMismatch { expected: expected_namespace, got: namespace });
        }
        if n_dst_blocks == 0 {
            return Ok(());
        }
        let total_toks = n_dst_blocks * BLOCK;
        if src_start.saturating_add(total_toks) > self.tokens.len() {
            return Err(IkvError::LayoutInvalid("requested slice exceeds cartridge tokens".into()));
        }
        let stride = self.header.full_page_stride()?;
        let kvb = self.header.kvb;
        if src_start.is_multiple_of(BLOCK) {
            let base_page = src_start / BLOCK;
            let mut verified_pages: Vec<Vec<u8>> = Vec::with_capacity(n_dst_blocks);
            for b in 0..n_dst_blocks {
                let mut page_buf = vec![0u8; stride];
                self.read_verified_full_page(base_page + b, &mut page_buf)?;
                verified_pages.push(page_buf);
            }
            for (b, page_buf) in verified_pages.iter().enumerate() {
                write_block(b, page_buf)?;
            }
            return Ok(());
        }

        // Unaligned offset `rem in 1..63`: verify all `n_dst_blocks + 1` source pages FIRST
        // so a corrupt page `k` aborts BEFORE writing a single byte to any destination slot!
        let rem = src_start % BLOCK;
        let first_part = BLOCK - rem;
        let start_page_idx = src_start / BLOCK;
        let n_src_pages = n_dst_blocks + 1;
        let mut verified_pages: Vec<Vec<u8>> = Vec::with_capacity(n_src_pages);
        for p in 0..n_src_pages {
            let mut page_buf = vec![0u8; stride];
            self.read_verified_full_page(start_page_idx + p, &mut page_buf)?;
            verified_pages.push(page_buf);
        }
        let mut assembled = vec![0u8; stride];
        for b in 0..n_dst_blocks {
            copy_full_block_rows(&verified_pages[b], rem, &mut assembled, 0, first_part, kvb);
            copy_full_block_rows(&verified_pages[b + 1], 0, &mut assembled, first_part, rem, kvb);
            write_block(b, &assembled)?;
        }
        Ok(())
    }
}

/// Immutable startup catalog of validated `.ikv` cartridges for `inky serve --ikv-dir`,
/// indexed by 64-token rolling anchors for `O(1)` arbitrary-offset lookup in fleet namespace `0`.
/// Fails closed if ANY `.ikv` file in `--ikv-dir` violates format, alignment, BOS-strip, SHA-256,
/// token-bounds, `kvb`, or model-fingerprint conformance rules (never silently skips or repairs).
#[derive(Default, Debug)]
pub struct IkvCatalog {
    cartridges: Vec<MountedIkv>,
    anchors: HashMap<u64, Vec<(usize, u32)>>,
}

impl IkvCatalog {
    pub fn from_cartridges(cartridges: Vec<MountedIkv>) -> Self {
        let mut anchors: HashMap<u64, Vec<(usize, u32)>> = HashMap::new();
        for (c_idx, cart) in cartridges.iter().enumerate() {
            let toks = cart.tokens();
            let full_pages = toks.len() / BLOCK;
            for p in 0..full_pages {
                let h = stitch_hash_64(&toks[p * BLOCK..(p + 1) * BLOCK]);
                anchors.entry(h).or_default().push((c_idx, p as u32));
            }
        }
        Self { cartridges, anchors }
    }

    pub fn load_dir(dir: &Path, expected_kvb: u32, expected_model_fp: u64) -> Result<Self, String> {
        let sym_meta = fs::symlink_metadata(dir)
            .map_err(|e| format!("cannot access --ikv-dir {}: {e}", dir.display()))?;
        if sym_meta.file_type().is_symlink() {
            return Err(format!("rule file_type: refusing symlink --ikv-dir {}", dir.display()));
        }
        if !sym_meta.is_dir() {
            return Err(format!("--ikv-dir {} is not a directory", dir.display()));
        }
        let mut ikv_paths = Vec::new();
        collect_ikv_files_sorted(dir, &mut ikv_paths)?;
        let mut loaded = Vec::with_capacity(ikv_paths.len());
        for p in ikv_paths {
            let cart = MountedIkv::open_verified(&p, Some(expected_kvb), Some(expected_model_fp))
                .map_err(|err| format!("refused non-conformant .ikv cartridge {}: {err}", p.display()))?;
            loaded.push(cart);
        }
        Ok(Self::from_cartridges(loaded))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cartridges.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cartridges.is_empty()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&MountedIkv> {
        self.cartridges.get(idx)
    }

    #[inline]
    pub fn lookup_anchor(&self, hash64: u64) -> Option<&[(usize, u32)]> {
        self.anchors.get(&hash64).map(Vec::as_slice)
    }
}

fn collect_ikv_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read --ikv-dir {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("rule file_type: refusing symlink {} in --ikv-dir", path.display()));
        }
        if meta.is_dir() {
            collect_ikv_files_sorted(&path, out)?;
        } else if meta.is_file() && path.extension().and_then(|s| s.to_str()) == Some("ikv") {
            out.push(path);
        }
    }
    Ok(())
}

/// Write a complete, 4096-aligned, SHA-256-checksummed `.ikv` cartridge atomically to `out_path`.
#[allow(clippy::too_many_arguments)]
pub fn write_ikv_cartridge_raw(
    out_path: &Path,
    source_name: &str,
    kvb: u32,
    model_vocab: u32,
    model_fingerprint: u64,
    sink_prefix_tokens: u32,
    tokens: &[u32],
    full_pages: &[Vec<u8>],
    swa_tail_bytes: &[u8],
    cs_tail_bytes: &[u8],
) -> Result<IkvHeader, String> {
    if kvb != 1 && kvb != 2 {
        return Err(format!("invalid kvb {kvb} (expected 1 or 2)"));
    }
    if !(1..=1024).contains(&sink_prefix_tokens) {
        return Err(format!("sink_prefix_tokens {sink_prefix_tokens} must be in 1..=1024"));
    }
    if tokens.is_empty() {
        return Err("cannot pack an empty token sequence".into());
    }
    let n_tokens = tokens.len() as u64;
    let n_pages = tokens.len().div_ceil(BLOCK);
    let full_stride = BlockKind::Full.stride_bytes(kvb).map_err(|e| e.to_string())? as usize;
    if full_pages.len() != n_pages || full_pages.iter().any(|p| p.len() != full_stride) {
        return Err("full_pages count or page stride mismatch".into());
    }
    let swa_tail_len = tokens.len().min(EXT) as u32;
    let expected_swa_bytes = WINDOW_PASSES * 2 * NKV * (swa_tail_len as usize) * HD * (kvb as usize);
    if swa_tail_bytes.len() != expected_swa_bytes {
        return Err(format!(
            "swa_tail_bytes length {} != expected {expected_swa_bytes}",
            swa_tail_bytes.len()
        ));
    }
    let expected_cs_bytes = N_SLOT * NCH * 3 * 4;
    if cs_tail_bytes.len() != expected_cs_bytes {
        return Err(format!(
            "cs_tail_bytes length {} != expected {expected_cs_bytes}",
            cs_tail_bytes.len()
        ));
    }

    let mut clean_name_len = source_name.len().min(MAX_SOURCE_NAME_BYTES);
    while clean_name_len > 0 && !source_name.is_char_boundary(clean_name_len) {
        clean_name_len -= 1;
    }
    let clean_name = &source_name[..clean_name_len];
    let hdr_bytes = align_up((FIXED_HEADER_BYTES + clean_name_len) as u64, IKV_ALIGN);
    let tokens_off = hdr_bytes;
    let tokens_len = n_tokens * 4;
    let page_hashes_off = align_up(tokens_off + tokens_len, IKV_ALIGN);
    let page_hashes_len = (n_pages as u64) * 32;
    let full_pages_off = align_up(page_hashes_off + page_hashes_len, IKV_ALIGN);
    let full_pages_len = (n_pages as u64) * (full_stride as u64);
    let swa_tail_off = align_up(full_pages_off + full_pages_len, IKV_ALIGN);
    let swa_tail_len_bytes = swa_tail_bytes.len() as u64;
    let cs_tail_off = align_up(swa_tail_off + swa_tail_len_bytes, IKV_ALIGN);
    let cs_tail_len = cs_tail_bytes.len() as u64;
    let total_file_bytes = align_up(cs_tail_off + cs_tail_len, IKV_ALIGN);

    let mut page_hashes = Vec::with_capacity(n_pages);
    for page in full_pages {
        let mut h = Sha256::new();
        h.update(page);
        page_hashes.push(h.finalize());
    }

    let flags = if sink_prefix_tokens > 0 { IKV_FLAG_SINK_STRIPPED } else { 0 };
    let mut header = IkvHeader {
        magic: IKV_MAGIC,
        version: IKV_VERSION,
        flags,
        kvb,
        model_vocab,
        model_fingerprint,
        n_tokens,
        swa_tail_len,
        n_full_slots: FULL_PASSES as u32,
        n_swa_slots: WINDOW_PASSES as u32,
        nkv: NKV as u32,
        hd: HD as u32,
        page_toks: BLOCK as u32,
        tokens_off,
        tokens_len,
        page_hashes_off,
        page_hashes_len,
        full_pages_off,
        full_pages_len,
        swa_tail_off,
        swa_tail_len_bytes,
        cs_tail_off,
        cs_tail_len,
        total_file_bytes,
        source_name_len: clean_name_len as u32,
        sink_prefix_tokens,
        file_sha256: [0u8; 32],
        source_name: clean_name.to_string(),
    };

    // Compute whole-file SHA-256 over the exact 4096-aligned stream with zeroed `file_sha256`.
    let zero_hdr_page = header.serialize_page();
    let mut whole = Sha256::new();
    let mut sim_pos = 0u64;
    let feed_zeros = |h: &mut Sha256, cur: &mut u64, target: u64| {
        static ZEROS: [u8; 4096] = [0u8; 4096];
        while *cur < target {
            let n = ((target - *cur) as usize).min(ZEROS.len());
            h.update(&ZEROS[..n]);
            *cur += n as u64;
        }
    };
    whole.update(&zero_hdr_page);
    sim_pos += zero_hdr_page.len() as u64;
    debug_assert_eq!(sim_pos, tokens_off);
    for &t in tokens {
        whole.update(&t.to_le_bytes());
    }
    sim_pos += tokens_len;
    feed_zeros(&mut whole, &mut sim_pos, page_hashes_off);
    for ph in &page_hashes {
        whole.update(ph);
    }
    sim_pos += page_hashes_len;
    feed_zeros(&mut whole, &mut sim_pos, full_pages_off);
    for page in full_pages {
        whole.update(page);
    }
    sim_pos += full_pages_len;
    feed_zeros(&mut whole, &mut sim_pos, swa_tail_off);
    whole.update(swa_tail_bytes);
    sim_pos += swa_tail_len_bytes;
    feed_zeros(&mut whole, &mut sim_pos, cs_tail_off);
    whole.update(cs_tail_bytes);
    sim_pos += cs_tail_len;
    feed_zeros(&mut whole, &mut sim_pos, total_file_bytes);
    header.file_sha256 = whole.finalize();

    let final_hdr_page = header.serialize_page();
    let parent = out_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    let stem = out_path.file_name().and_then(|s| s.to_str()).unwrap_or("cartridge.ikv");
    let nonce = IKV_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{stem}.tmp.{:08x}.{nonce:016x}", std::process::id()));

    let open_res = {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        }
        opts.open(&tmp_path)
    };
    let file = open_res.map_err(|e| format!("create temp {}: {e}", tmp_path.display()))?;
    set_nocache(&file);

    let write_res: Result<(), String> = (|| {
        let mut w = BufWriter::with_capacity(4 << 20, file);
        let mut cur = 0u64;
        let pad_to = |w: &mut BufWriter<File>, cur: &mut u64, target: u64| -> Result<(), String> {
            static ZEROS: [u8; 4096] = [0u8; 4096];
            while *cur < target {
                let n = ((target - *cur) as usize).min(ZEROS.len());
                w.write_all(&ZEROS[..n]).map_err(|e| format!("write alignment pad: {e}"))?;
                *cur += n as u64;
            }
            Ok(())
        };
        w.write_all(&final_hdr_page).map_err(|e| format!("write header: {e}"))?;
        cur += final_hdr_page.len() as u64;
        for &t in tokens {
            w.write_all(&t.to_le_bytes()).map_err(|e| format!("write tokens: {e}"))?;
        }
        cur += tokens_len;
        pad_to(&mut w, &mut cur, page_hashes_off)?;
        for ph in &page_hashes {
            w.write_all(ph).map_err(|e| format!("write page_hashes: {e}"))?;
        }
        cur += page_hashes_len;
        pad_to(&mut w, &mut cur, full_pages_off)?;
        for page in full_pages {
            w.write_all(page).map_err(|e| format!("write full_pages: {e}"))?;
        }
        cur += full_pages_len;
        pad_to(&mut w, &mut cur, swa_tail_off)?;
        w.write_all(swa_tail_bytes).map_err(|e| format!("write swa_tail: {e}"))?;
        cur += swa_tail_len_bytes;
        pad_to(&mut w, &mut cur, cs_tail_off)?;
        w.write_all(cs_tail_bytes).map_err(|e| format!("write cs_tail: {e}"))?;
        cur += cs_tail_len;
        pad_to(&mut w, &mut cur, total_file_bytes)?;
        w.flush().map_err(|e| format!("flush {}: {e}", tmp_path.display()))?;
        let inner = w.into_inner().map_err(|e| format!("into_inner {}: {e}", tmp_path.display()))?;
        inner.sync_all().map_err(|e| format!("fsync {}: {e}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("rename {} -> {}: {err}", tmp_path.display(), out_path.display()));
    }
    if let Ok(dir_f) = File::open(parent) {
        let _ = dir_f.sync_all();
    }
    Ok(header)
}

#[derive(Clone, Debug)]
pub struct IkvPackReport {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub source_name: String,
    pub n_tokens: usize,
    pub sink_prefix_tokens: usize,
    pub kvb: u32,
    pub file_bytes: u64,
    pub prefill_ms: f64,
    pub write_ms: f64,
    pub sha256: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct IkvInspectReport {
    pub path: PathBuf,
    pub header: IkvHeader,
    pub sha256_ok: bool,
}

pub fn inspect_ikv_file(path: &Path) -> Result<IkvInspectReport, IkvError> {
    let cart = MountedIkv::open_verified(path, None, None)?;
    Ok(IkvInspectReport {
        path: path.to_path_buf(),
        header: cart.header,
        sha256_ok: true,
    })
}

pub fn print_inspect_report(rep: &IkvInspectReport) {
    let h = &rep.header;
    let kv_desc = if h.kvb == 1 { "1 (kv8)" } else { "2 (fp16)" };
    let sink_str = if (h.flags & IKV_FLAG_SINK_STRIPPED) != 0 {
        format!("stripped ({} BOS sink-absorber tokens)", h.sink_prefix_tokens)
    } else {
        "none".to_string()
    };
    println!("File              : {}", rep.path.display());
    println!("Source            : {}", h.source_name);
    println!("Format            : INKYIKV{} | kvb: {} | alignment: {} B", h.version, kv_desc, IKV_ALIGN);
    println!("Model Fingerprint : 0x{:016x} (vocab: {})", h.model_fingerprint, h.model_vocab);
    println!(
        "Tokens            : {} tokens ({} pages x {} tok) | SWA tail: {} tok | sink prefix: {}",
        h.n_tokens,
        h.n_pages(),
        h.page_toks,
        h.swa_tail_len,
        sink_str
    );
    println!(
        "Geometry          : {} Full + {} Window passes | {} KV heads x {} dim",
        h.n_full_slots, h.n_swa_slots, h.nkv, h.hd
    );
    println!(
        "Byte Size         : {} bytes ({:.2} MiB)",
        h.total_file_bytes,
        h.total_file_bytes as f64 / (1024.0 * 1024.0)
    );
    println!("Sections (4096-byte aligned):");
    for (name, off, len) in [
        ("tokens", h.tokens_off, h.tokens_len),
        ("page_hashes", h.page_hashes_off, h.page_hashes_len),
        ("full_pages", h.full_pages_off, h.full_pages_len),
        ("swa_tail", h.swa_tail_off, h.swa_tail_len_bytes),
        ("cs_tail", h.cs_tail_off, h.cs_tail_len),
    ] {
        println!("  {name:<12}: off 0x{off:010x} | len {:>12} B", len);
    }
    println!(
        "SHA-256           : {} ({})",
        if rep.sha256_ok { "OK" } else { "FAILED" },
        hex_sha256(&h.file_sha256)
    );
}

fn is_skipped_ext(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BINARY_EXTS.iter().any(|&e| e == lower)
}

fn collect_text_inputs(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, String, String)>) -> Result<(), String> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if SKIP_DIRS.contains(&name) {
                continue;
            }
            collect_text_inputs(root, &path, out)?;
        } else if meta.is_file() && !is_skipped_ext(&path) {
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            if bytes.is_empty() || bytes[..bytes.len().min(8192)].contains(&0) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((path, rel, text));
        }
    }
    Ok(())
}

/// Pack one file or every UTF-8 text file in a directory into `.ikv` cartridge(s) using `Engine`.
pub fn pack_path(
    input: &Path,
    output: &Path,
    model_path: &str,
    ctx_override: Option<usize>,
    kv8: bool,
    no_mpp: bool,
    max_context_limit: usize,
) -> Result<Vec<IkvPackReport>, String> {
    if !input.exists() {
        return Err(format!("input path does not exist: {}", input.display()));
    }
    let mut jobs: Vec<(PathBuf, PathBuf, String, String)> = Vec::new();
    if input.is_file() {
        let bytes = fs::read(input).map_err(|e| format!("read {}: {e}", input.display()))?;
        if bytes.is_empty() {
            return Err(format!("input file is empty: {}", input.display()));
        }
        if bytes[..bytes.len().min(8192)].contains(&0) {
            return Err(format!("input file appears binary: {}", input.display()));
        }
        let text = String::from_utf8(bytes).map_err(|_| format!("input file is not valid UTF-8: {}", input.display()))?;
        let fname = input.file_name().and_then(|s| s.to_str()).unwrap_or("input").to_string();
        let out_file = if output.is_dir() || output.as_os_str().to_string_lossy().ends_with('/') {
            output.join(format!("{fname}.ikv"))
        } else {
            output.to_path_buf()
        };
        jobs.push((input.to_path_buf(), out_file, fname, text));
    } else if input.is_dir() {
        if output.exists() && !output.is_dir() {
            return Err(format!(
                "when -i {} is a directory, -o {} must be an output directory",
                input.display(),
                output.display()
            ));
        }
        let mut collected = Vec::new();
        collect_text_inputs(input, input, &mut collected)?;
        if collected.is_empty() {
            return Err(format!("no non-empty UTF-8 text files found in {}", input.display()));
        }
        for (in_p, rel, text) in collected {
            let out_p = output.join(format!("{rel}.ikv"));
            jobs.push((in_p, out_p, rel, text));
        }
    } else {
        return Err(format!("unsupported input path: {}", input.display()));
    }

    // Load GGUF + Tokenizer first so we can tokenize all inputs and size Engine context cleanly.
    let probe_prepared =
        Engine::prepare_model(model_path, 4096).map_err(|e| format!("could not load {model_path}: {e}"))?;
    let tk = Tokenizer::try_load(&probe_prepared.g).map_err(|e| format!("could not load {model_path}: {e}"))?;
    drop(probe_prepared);

    let sink_toks = tk.encode(CANONICAL_SINK_PREFIX, true);
    if sink_toks.is_empty() {
        return Err("canonical sink prefix encoded to 0 tokens".into());
    }

    let mut tokenized_jobs = Vec::with_capacity(jobs.len());
    let mut max_needed_ctx = 4096usize;
    for (in_p, out_p, source_name, text) in jobs {
        // Plain-text BPE encoding (`parse_special = false`), matching `serve/prompt.rs` token-for-token!
        let file_toks = tk.encode(&text, false);
        if file_toks.is_empty() {
            return Err(format!("file {} tokenized to 0 tokens", in_p.display()));
        }
        let total_len = sink_toks.len() + file_toks.len();
        let needed_ctx = (total_len + BLOCK).div_ceil(BLOCK) * BLOCK;
        if needed_ctx > max_context_limit {
            return Err(format!(
                "{} ({} tokens + {} prefix) exceeds max context {max_context_limit}",
                in_p.display(),
                file_toks.len(),
                sink_toks.len()
            ));
        }
        if let Some(explicit_ctx) = ctx_override {
            if total_len >= explicit_ctx {
                return Err(format!(
                    "{} ({} tokens + {} prefix = {total_len}) exceeds -c {explicit_ctx}",
                    in_p.display(),
                    file_toks.len(),
                    sink_toks.len()
                ));
            }
        }
        max_needed_ctx = max_needed_ctx.max(needed_ctx);
        tokenized_jobs.push((in_p, out_p, source_name, file_toks));
    }

    let eff_ctx = ctx_override.unwrap_or(max_needed_ctx);
    crate::engine::KV8.store(kv8, Ordering::Relaxed);
    crate::engine::DISABLE_MPP.store(no_mpp, Ordering::Relaxed);
    crate::engine::FULL_ATTN_BUDGET.store(0, Ordering::Relaxed);
    let chunk = Engine::prefill_chunk_for(eff_ctx)?;
    let prepared = Engine::prepare_model(model_path, eff_ctx).map_err(|e| format!("could not load {model_path}: {e}"))?;
    let eng = prepared.into_engine(kv8, chunk).map_err(|e| format!("could not load {model_path}: {e}"))?;
    eng.tail.set(false);
    let eff_chunk = eng.chunk.min(4096);
    eng.ensure_batch(eff_chunk);
    let lane = Lane::new(&eng);
    let run = eng.on(&lane);
    let model_fingerprint = eng.model_fingerprint();
    let kvb = eng.kv_bytes_per_elem();
    let full_stride = BlockKind::Full.stride_bytes(kvb).map_err(|e| e.to_string())? as usize;

    let mut reports = Vec::with_capacity(tokenized_jobs.len());
    for (in_p, out_p, source_name, file_toks) in tokenized_jobs {
        let p_len = sink_toks.len();
        let n_toks = file_toks.len();
        let total_len = p_len + n_toks;
        run.reset();
        run.reserve(total_len + 1, false);
        run.try_set_tokens(0, &sink_toks)?;
        run.try_set_tokens(p_len, &file_toks)?;

        let t_pf = Instant::now();
        let mut off = 0usize;
        while off < total_len {
            let t = (total_len - off).min(eff_chunk);
            let cb = eng.gpu.cmd();
            eng.encode_spans(&cb, &[Span { lane: &lane, p0: off, t }], false, false);
            cb.commit();
            cb.waitUntilCompleted();
            crate::metal::wait_completed(&cb, "ikv pack prefill", off)?;
            off += t;
        }
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;

        let t_wr = Instant::now();
        let n_pages = n_toks.div_ceil(BLOCK);
        let mut pages = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let valid = (n_toks - p * BLOCK).min(BLOCK);
            let mut page = vec![0u8; full_stride];
            // Strip `p_len` BOS sink-absorber tokens by starting extraction at `p_len + p * BLOCK`!
            run.extract_full_page_into(p_len + p * BLOCK, valid, &mut page);
            pages.push(page);
        }
        let swa_tail_len = n_toks.min(EXT);
        let swa_bytes_len = WINDOW_PASSES * 2 * NKV * swa_tail_len * HD * (kvb as usize);
        let mut swa_tail = vec![0u8; swa_bytes_len];
        run.extract_swa_tail_into(total_len, swa_tail_len, &mut swa_tail);
        let cs_tail = run.get_cs();

        let header = write_ikv_cartridge_raw(
            &out_p,
            &source_name,
            kvb,
            eng.n_vocab as u32,
            model_fingerprint,
            p_len as u32,
            &file_toks,
            &pages,
            &swa_tail,
            &cs_tail,
        )?;
        let write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
        reports.push(IkvPackReport {
            input_path: in_p,
            output_path: out_p,
            source_name,
            n_tokens: n_toks,
            sink_prefix_tokens: p_len,
            kvb,
            file_bytes: header.total_file_bytes,
            prefill_ms,
            write_ms,
            sha256: header.file_sha256,
        });
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::{key_row, metal_in_slot_byte_offset, Kv};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nonce = IKV_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("inky-ikv-test-{tag}-{}-{nonce}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_synthetic_cartridge(
        path: &Path,
        kvb: u32,
        model_fp: u64,
        n_tokens: usize,
    ) -> (IkvHeader, Vec<u32>, Vec<Vec<u8>>) {
        let stride = BlockKind::Full.stride_bytes(kvb).unwrap() as usize;
        let n_pages = n_tokens.div_ceil(BLOCK);
        let tokens: Vec<u32> = (0..n_tokens).map(|i| ((i * 31 + 7) % 50_000) as u32).collect();
        let mut pages = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let mut page = vec![0u8; stride];
            let valid = (n_tokens - p * BLOCK).min(BLOCK);
            let row = HD * (kvb as usize);
            for pass in 0..FULL_PASSES {
                for (plane_i, plane) in [(0usize, Kv::Key), (1usize, Kv::Value)] {
                    for head in 0..NKV {
                        for ib in 0..valid {
                            let gpos = p * BLOCK + ib;
                            let off =
                                key_row(0, BlockKind::Full, kvb, pass as u32, plane, head as u32, ib as u32).unwrap()
                                    as usize;
                            let tag = ((gpos * 131 + pass * 17 + plane_i * 7 + head * 3) & 0xFF) as u8;
                            page[off..off + row].fill(tag);
                        }
                    }
                }
            }
            pages.push(page);
        }
        let swa_len = n_tokens.min(EXT);
        let swa_bytes = vec![0x5Au8; WINDOW_PASSES * 2 * NKV * swa_len * HD * (kvb as usize)];
        let cs_bytes = vec![0x3Cu8; N_SLOT * NCH * 3 * 4];
        let hdr = write_ikv_cartridge_raw(
            path,
            "src/synthetic.rs",
            kvb,
            65536,
            model_fp,
            16,
            &tokens,
            &pages,
            &swa_bytes,
            &cs_bytes,
        )
        .unwrap();
        (hdr, tokens, pages)
    }

    fn resign_ikv_bytes(bytes: &mut [u8], tokens_off: usize) {
        bytes[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].fill(0);
        let mut h = Sha256::new();
        h.update(&bytes[..tokens_off]);
        h.update(&bytes[tokens_off..]);
        let digest = h.finalize();
        bytes[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].copy_from_slice(&digest);
    }

    #[test]
    fn ikv_roundtrip_inspect_and_unaligned_span_assembly_match_metal_layout() {
        let dir = unique_tmp_dir("roundtrip");
        for kvb in [2u32, 1u32] {
            // Spot-check O(1) `key_row` against shader-parsed `metal_in_slot_byte_offset`.
            for &(pass, plane, head, ib) in &[
                (0u32, Kv::Key, 0u32, 0u32),
                (3u32, Kv::Value, 5u32, 19u32),
                (7u32, Kv::Key, 7u32, 63u32),
            ] {
                assert_eq!(
                    key_row(0, BlockKind::Full, kvb, pass, plane, head, ib).unwrap(),
                    metal_in_slot_byte_offset(BlockKind::Full, kvb, pass, plane, head, ib).unwrap()
                );
            }

            let p = dir.join(format!("cart_kvb{kvb}.ikv"));
            let fp = 0xCAFE_BABE_1234_5678u64;
            let (hdr, toks, _pages) = write_synthetic_cartridge(&p, kvb, fp, 200);
            assert_eq!(hdr.total_file_bytes % IKV_ALIGN, 0);
            assert_eq!(hdr.flags, IKV_FLAG_SINK_STRIPPED);

            let rep = inspect_ikv_file(&p).unwrap();
            assert!(rep.sha256_ok);
            assert_eq!(rep.header, hdr);

            let cart = MountedIkv::open_verified(&p, Some(kvb), Some(fp)).unwrap();
            assert_eq!(cart.tokens(), toks.as_slice());

            // Verify unaligned offset (+19 tokens!) assembles exact rows matching Metal in-slot offsets!
            let src_start = 19usize;
            let n_blocks = 2usize;
            let mut out_blocks: Vec<Vec<u8>> = Vec::new();
            cart.read_full_span_into_blocks(0, 0, src_start, n_blocks, |_, bytes| {
                out_blocks.push(bytes.to_vec());
                Ok(())
            })
            .unwrap();
            assert_eq!(out_blocks.len(), 2);
            let row = HD * (kvb as usize);
            for (b_idx, blk_bytes) in out_blocks.iter().enumerate() {
                for ib in 0..BLOCK {
                    let gpos = src_start + b_idx * BLOCK + ib;
                    for pass in 0..FULL_PASSES {
                        for (plane_i, plane) in [(0usize, Kv::Key), (1usize, Kv::Value)] {
                            for head in 0..NKV {
                                let off = key_row(
                                    0,
                                    BlockKind::Full,
                                    kvb,
                                    pass as u32,
                                    plane,
                                    head as u32,
                                    ib as u32,
                                )
                                .unwrap() as usize;
                                let expected_tag =
                                    ((gpos * 131 + pass * 17 + plane_i * 7 + head * 3) & 0xFF) as u8;
                                assert!(
                                    blk_bytes[off..off + row].iter().all(|&x| x == expected_tag),
                                    "mismatch at kvb={kvb} blk={b_idx} ib={ib} pass={pass} plane={plane_i} head={head}"
                                );
                            }
                        }
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ikv_rejects_every_non_conformant_cartridge_rule_by_exact_name() {
        let dir = unique_tmp_dir("rejections");
        let valid_path = dir.join("valid.ikv");
        let fp = 0x1122_3344_5566_7788u64;
        let (hdr, _, _) = write_synthetic_cartridge(&valid_path, 1, fp, 65);
        let orig_bytes = fs::read(&valid_path).unwrap();

        // 1. Magic rule (`rule magic`)
        let bad_magic = dir.join("bad_magic.ikv");
        let mut bm = orig_bytes.clone();
        bm[0] ^= 0xFF;
        fs::write(&bad_magic, &bm).unwrap();
        let e = inspect_ikv_file(&bad_magic).unwrap_err();
        assert!(matches!(e, IkvError::BadMagic(_)) && e.to_string().contains("rule magic"), "{e}");

        // 2. Version rule (`rule version`)
        let bad_ver = dir.join("bad_ver.ikv");
        let mut bv = orig_bytes.clone();
        bv[8..12].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&bad_ver, &bv).unwrap();
        let e = inspect_ikv_file(&bad_ver).unwrap_err();
        assert!(matches!(e, IkvError::UnsupportedVersion(99)) && e.to_string().contains("rule version"), "{e}");

        // 3. BOS-strip rule (`rule bos_strip`: missing flag, unknown flag bit, 0 sink tokens, >1024 sink tokens)
        for (flags_val, sink_val) in [(0u32, 16u32), (0x3u32, 16u32), (IKV_FLAG_SINK_STRIPPED, 0u32), (IKV_FLAG_SINK_STRIPPED, 1025u32)] {
            let mut b = orig_bytes.clone();
            b[12..16].copy_from_slice(&flags_val.to_le_bytes());
            b[156..160].copy_from_slice(&sink_val.to_le_bytes());
            let p = dir.join(format!("bad_bos_{flags_val}_{sink_val}.ikv"));
            fs::write(&p, &b).unwrap();
            let e = inspect_ikv_file(&p).unwrap_err();
            assert!(matches!(e, IkvError::BosStripInvalid { .. }) && e.to_string().contains("rule bos_strip"), "{e}");
        }

        // 4. Invalid kvb (`rule kvb`) & mismatched kvb (`rule kvb_match`)
        for bad_kvb in [0u32, 3u32, 4u32] {
            let mut b = orig_bytes.clone();
            b[16..20].copy_from_slice(&bad_kvb.to_le_bytes());
            let p = dir.join(format!("bad_kvb_{bad_kvb}.ikv"));
            fs::write(&p, &b).unwrap();
            let e = inspect_ikv_file(&p).unwrap_err();
            assert!(matches!(e, IkvError::InvalidKvb(_)) && e.to_string().contains("rule kvb"), "{e}");
        }
        let e = MountedIkv::open_verified(&valid_path, Some(2), Some(fp)).unwrap_err();
        assert!(matches!(e, IkvError::KvbMismatch { expected: 2, got: 1 }) && e.to_string().contains("rule kvb_match"), "{e}");

        // 5. Model fingerprint rule (`rule model_fingerprint`)
        let e = MountedIkv::open_verified(&valid_path, Some(1), Some(fp ^ 1)).unwrap_err();
        assert!(matches!(e, IkvError::ModelFingerprintMismatch { .. }) && e.to_string().contains("rule model_fingerprint"), "{e}");

        // 6. 4096-byte section alignment rule (`rule alignment_4096`)
        for (hdr_off, field_name) in [
            (64usize, "tokens_off"),
            (80usize, "page_hashes_off"),
            (96usize, "full_pages_off"),
            (112usize, "swa_tail_off"),
            (128usize, "cs_tail_off"),
            (144usize, "total_file_bytes"),
        ] {
            let mut b = orig_bytes.clone();
            let cur = u64::from_le_bytes(b[hdr_off..hdr_off + 8].try_into().unwrap());
            b[hdr_off..hdr_off + 8].copy_from_slice(&(cur + 64).to_le_bytes());
            let p = dir.join(format!("unaligned_{field_name}.ikv"));
            fs::write(&p, &b).unwrap();
            let e = inspect_ikv_file(&p).unwrap_err();
            assert!(
                matches!(e, IkvError::AlignmentInvalid { field, .. } if field == field_name)
                    && e.to_string().contains("rule alignment_4096"),
                "{field_name}: {e}"
            );
        }

        // 7. Geometry rule (`rule geometry`) & section layout / non-zero padding (`rule section_layout`)
        let mut bad_geom = orig_bytes.clone();
        bad_geom[44..48].copy_from_slice(&7u32.to_le_bytes()); // n_full_slots = 7 != 8
        let p_geom = dir.join("bad_geom.ikv");
        fs::write(&p_geom, &bad_geom).unwrap();
        let e = inspect_ikv_file(&p_geom).unwrap_err();
        assert!(matches!(e, IkvError::IncompatibleGeometry(_)) && e.to_string().contains("rule geometry"), "{e}");

        let mut dirty_hdr_pad = orig_bytes.clone();
        dirty_hdr_pad[4095] = 0xAA;
        let p_hpad = dir.join("dirty_hdr_pad.ikv");
        fs::write(&p_hpad, &dirty_hdr_pad).unwrap();
        let e = inspect_ikv_file(&p_hpad).unwrap_err();
        assert!(matches!(e, IkvError::LayoutInvalid(_)) && e.to_string().contains("rule section_layout"), "{e}");

        let mut extra_tail = orig_bytes.clone();
        extra_tail.extend_from_slice(&[0u8; 4096]);
        let p_extra = dir.join("extra_tail.ikv");
        fs::write(&p_extra, &extra_tail).unwrap();
        let e = inspect_ikv_file(&p_extra).unwrap_err();
        assert!(matches!(e, IkvError::LayoutInvalid(_)) && e.to_string().contains("rule section_layout"), "{e}");

        // 8. Truncation rule (`rule file_bounds`)
        for (label, cut) in [("trunc_hdr", 1024usize), ("trunc_body", orig_bytes.len() - 4096)] {
            let p = dir.join(format!("{label}.ikv"));
            fs::write(&p, &orig_bytes[..cut]).unwrap();
            let e = inspect_ikv_file(&p).unwrap_err();
            assert!(matches!(e, IkvError::Truncated { .. }) && e.to_string().contains("rule file_bounds"), "{e}");
        }

        // 9. SHA-256 rule (`rule sha256`) verified BEFORE mounting/reading K/V payload!
        for (label, off) in [
            ("tokens", hdr.tokens_off as usize + 4),
            ("full_pages", hdr.full_pages_off as usize + 512),
            ("cs_tail", hdr.cs_tail_off as usize + 64),
        ] {
            let p = dir.join(format!("corrupt_{label}.ikv"));
            let mut corrupted = orig_bytes.clone();
            corrupted[off] ^= 0x01;
            fs::write(&p, &corrupted).unwrap();
            let e = MountedIkv::open_verified(&p, Some(1), Some(fp)).unwrap_err();
            assert!(matches!(e, IkvError::ChecksumMismatch { .. }) && e.to_string().contains("rule sha256"), "{e}");
        }

        // 10. Token bounds rule (`rule token_bounds`: validly SHA-256-signed cartridge with token >= model_vocab)
        let mut oob_bytes = orig_bytes.clone();
        let tok_pos = hdr.tokens_off as usize + 12;
        oob_bytes[tok_pos..tok_pos + 4].copy_from_slice(&65536u32.to_le_bytes()); // >= model_vocab (65536)
        resign_ikv_bytes(&mut oob_bytes, hdr.tokens_off as usize);
        let p_oob = dir.join("oob_token.ikv");
        fs::write(&p_oob, &oob_bytes).unwrap();
        let e = MountedIkv::open_verified(&p_oob, Some(1), Some(fp)).unwrap_err();
        assert!(
            matches!(e, IkvError::TokenOutOfBounds { index: 3, token: 65536, vocab: 65536 })
                && e.to_string().contains("rule token_bounds"),
            "{e}"
        );

        // 11. Namespace rule (`rule namespace`) & runtime pre-copy SHA-256 verification
        let live_path = dir.join("live_flip.ikv");
        fs::write(&live_path, &orig_bytes).unwrap();
        let mounted = MountedIkv::open_verified(&live_path, Some(1), Some(fp)).unwrap();
        let ns_err = mounted.read_full_span_into_blocks(7, 0, 0, 1, |_, _| Ok(())).unwrap_err();
        assert!(
            matches!(ns_err, IkvError::NamespaceMismatch { expected: 0, got: 7 })
                && ns_err.to_string().contains("rule namespace"),
            "{ns_err}"
        );

        // Flip 1 byte in page 1 on disk; unaligned read spanning pages 0..=1 must verify BOTH pages
        // BEFORE calling write_block on block 0 (`writes == 0`)!
        let mut flipped = orig_bytes.clone();
        let stride = hdr.full_page_stride().unwrap();
        flipped[hdr.full_pages_off as usize + stride + 128] ^= 0x80;
        fs::write(&live_path, &flipped).unwrap();
        let mut writes = 0usize;
        let rt_err = mounted
            .read_full_span_into_blocks(0, 0, 1, 1, |_, _| {
                writes += 1;
                Ok(())
            })
            .unwrap_err();
        assert_eq!(writes, 0, "corrupt page 1 must abort BEFORE writing any bytes to block 0");
        assert!(matches!(rt_err, IkvError::ChecksumMismatch { .. }) && rt_err.to_string().contains("rule sha256"), "{rt_err}");

        // 12. File-type / symlink rule (`rule file_type`) and strict fail-closed `IkvCatalog::load_dir`
        #[cfg(unix)]
        {
            let sym_path = dir.join("sym.ikv");
            std::os::unix::fs::symlink(&valid_path, &sym_path).unwrap();
            let sym_err = MountedIkv::open_verified(&sym_path, Some(1), Some(fp)).unwrap_err();
            assert!(matches!(sym_err, IkvError::BadFileType(_)) && sym_err.to_string().contains("rule file_type"), "{sym_err}");
        }
        let cat_ok_dir = dir.join("cat_ok");
        fs::create_dir_all(&cat_ok_dir).unwrap();
        fs::write(cat_ok_dir.join("good.ikv"), &orig_bytes).unwrap();
        let cat = IkvCatalog::load_dir(&cat_ok_dir, 1, fp).unwrap();
        assert_eq!(cat.len(), 1);

        // Adding a single corrupt or wrong-kvb file into `--ikv-dir` MUST fail closed naming the rule!
        let cat_bad_dir = dir.join("cat_bad");
        fs::create_dir_all(&cat_bad_dir).unwrap();
        fs::write(cat_bad_dir.join("good.ikv"), &orig_bytes).unwrap();
        fs::write(cat_bad_dir.join("corrupt.ikv"), &flipped).unwrap();
        let cat_err = IkvCatalog::load_dir(&cat_bad_dir, 1, fp).unwrap_err();
        assert!(cat_err.contains("rule sha256"), "expected fail-closed rule sha256 error, got: {cat_err}");

        let _ = fs::remove_dir_all(&dir);
    }
}
