//! Pre-compiled `.ikv` K/V cartridges (`inky ikv pack`, `inky ikv inspect`, `inky serve --ikv-dir`):
//! - Zero-RoPE position-independent `Full`-attention K/V storage aligned to 4096-byte pages (`F_NOCACHE` `pread`)
//! - Canonical BOS sink-absorber prefix (`CANONICAL_SINK_PREFIX`) stripped at pack time and version-pinned via SHA-256
//! - Exact Layer 3 `BlockKind::Full` slot layout (`[pass: 0..8][plane: 0..2][head: 0..8][ib: 0..64][HD * kvb]`)
//!   for both `kvb = 2` (FP16) and `kvb = 1` (`--kv8`), with zero dead SWA/`cs` payload sections (trailing `>= 1,024`
//!   tokens are healed via `encode_spans` across an approximate SWA + `cs` boundary-convergence ramp)
//! - Single-pass TOCTOU-free open verifying FIPS 180-4 `file_sha256`, per-page `page_hashes`, and mandatory
//!   constant-time RFC 2104 `HMAC-SHA256` (`--ikv-key-env`) before mounting, plus runtime corrupt-page quarantine

#[cfg(standalone_blocks)]
use crate::block_cache::stitch_hash_64;
use crate::blocks::{BlockKind, KvMode, BLOCK, FULL_PASSES, HD, NKV, WINDOW_PASSES};
#[cfg(not(standalone_blocks))]
use crate::engine::{Engine, Lane, LaneStore, Span};
#[cfg(not(standalone_blocks))]
use crate::serve::block_cache::stitch_hash_64;
use crate::spill::Sha256;
#[cfg(not(standalone_blocks))]
use crate::tokenizer::Tokenizer;
#[cfg(not(standalone_blocks))]
use objc2_metal::MTLCommandBuffer;
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(not(standalone_blocks))]
use std::time::Instant;

#[cfg(all(unix, standalone_blocks))]
use crate::libc;
// Only set_nocache (macOS F_NOCACHE) takes a raw fd; on Linux the import would be unused, and the trace checks
// build this file with -D warnings there.
#[cfg(target_os = "macos")]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
#[cfg(all(unix, any(test, not(standalone_blocks))))]
use std::os::unix::fs::PermissionsExt;

/// Fixed 8-byte file magic for `.ikv` cartridges.
pub const IKV_MAGIC: [u8; 8] = *b"INKYIKV1";
/// Binary `.ikv` format version. 2 since v2.0.3, whose prefill arithmetic differs from v2.0.2's, so no earlier
/// cartridge is loaded.
pub const IKV_VERSION: u32 = 2;
/// Mandatory byte alignment for header and all payload sections (`F_NOCACHE` page alignment).
pub const IKV_ALIGN: u64 = 4096;
/// Flag bit indicating `CANONICAL_SINK_PREFIX` was prepended during prefill and stripped on write.
pub const IKV_FLAG_SINK_STRIPPED: u32 = 1 << 0;
/// Flag bit indicating `hmac_sha256` stores an RFC 2104 `HMAC-SHA256` tag over the canonical stream.
pub const IKV_FLAG_HMAC_SHA256: u32 = 1 << 1;
/// Flag bit indicating the cartridge was packed on the non-MPP Metal 3 simdgroup path (`--no-mpp`).
pub const IKV_FLAG_NO_MPP: u32 = 1 << 2;

const IKV_KNOWN_FLAGS: u32 = IKV_FLAG_SINK_STRIPPED | IKV_FLAG_HMAC_SHA256 | IKV_FLAG_NO_MPP;

const FIXED_HEADER_BYTES: usize = 200;
const SHA256_FIELD_OFF: usize = 136;
const HMAC_FIELD_OFF: usize = 168;
const MAX_SOURCE_NAME_BYTES: usize = 3800;
pub const MAX_CART_TOKENS: u64 = 2 << 20;

/// Canonical ~16-token BOS sink-absorber prefix stripped during `.ikv` packing.
/// Absorbs token-0 attention sink spikes and warms short-convolution state before file token 0.
pub const CANONICAL_SINK_PREFIX: &str =
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Reference files:\n";

static IKV_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

#[cfg(not(standalone_blocks))]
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

#[cfg(not(standalone_blocks))]
const BINARY_EXTS: &[&str] = &[
    "gguf", "ikv", "blk", "bin", "o", "a", "so", "dylib", "dll", "exe", "wasm", "png", "jpg",
    "jpeg", "gif", "webp", "ico", "bmp", "pdf", "zip", "tar", "gz", "bz2", "xz", "zst", "7z",
    "mp3", "mp4", "mov", "avi", "wav", "flac", "ttf", "otf", "woff", "woff2", "pyc", "class",
];

#[inline]
const fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

/// Constant-time 32-byte tag comparison (`SHA-256` and `HMAC-SHA256`).
#[inline]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b.iter()).fold(0u8, |acc, (&x, &y)| acc | (x ^ y)) == 0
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

/// Version fingerprint of [`CANONICAL_SINK_PREFIX`] (first 8 LE bytes of `SHA-256(CANONICAL_SINK_PREFIX)`).
#[inline]
pub fn canonical_sink_prefix_hash() -> u64 {
    let mut h = Sha256::new();
    h.update(CANONICAL_SINK_PREFIX.as_bytes());
    let d = h.finalize();
    u64::from_le_bytes(d[0..8].try_into().unwrap())
}

/// Minimum secret length (256 bits) required for `.ikv` `HMAC-SHA256` keys.
pub const MIN_IKV_HMAC_KEY_BYTES: usize = 32;

/// Redacted, zeroize-on-drop `HMAC-SHA256` secret key loaded from `--ikv-key-env <VAR>`.
/// Intentionally omits `PartialEq` / `Eq` so secret keys have no non-constant-time equality,
/// and never prints, logs, or formats secret key bytes in `Debug` or error strings.
#[derive(Clone)]
pub struct IkvHmacKey(Vec<u8>);

impl fmt::Debug for IkvHmacKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IkvHmacKey([REDACTED])")
    }
}

impl Drop for IkvHmacKey {
    fn drop(&mut self) {
        for b in &mut self.0 {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

impl IkvHmacKey {
    #[cfg(any(test, standalone_blocks))]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < MIN_IKV_HMAC_KEY_BYTES {
            return Err(format!("HMAC key must be at least {MIN_IKV_HMAC_KEY_BYTES} bytes"));
        }
        Ok(Self(bytes.to_vec()))
    }

    /// Read and validate an HMAC key from environment variable `name` without leaking secret bytes in any error.
    pub fn from_env_with(
        flag: &str,
        name: &str,
        read_env: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) -> Result<Self, String> {
        let raw = read_env(name).map_err(|err| match err {
            std::env::VarError::NotPresent => format!("{flag} {name}: variable is not set"),
            std::env::VarError::NotUnicode(_) => format!("{flag} {name}: variable must contain valid UTF-8"),
        })?;
        if raw.is_empty() || raw.trim() != raw || raw.bytes().any(|b| b.is_ascii_control()) {
            return Err(format!(
                "{flag} {name} must contain a nonempty key without surrounding whitespace or control characters"
            ));
        }
        if raw.len() < MIN_IKV_HMAC_KEY_BYTES {
            return Err(format!("HMAC key in {name} must be at least {MIN_IKV_HMAC_KEY_BYTES} bytes"));
        }
        Ok(Self(raw.into_bytes()))
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// Pure-Rust streaming RFC 2104 `HMAC-SHA256` over [`Sha256`].
pub struct HmacSha256 {
    inner: Sha256,
    opad_key: [u8; 64],
}

impl Drop for HmacSha256 {
    fn drop(&mut self) {
        for b in &mut self.opad_key {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
    }
}

impl HmacSha256 {
    pub fn new(key: &IkvHmacKey) -> Self {
        Self::new_raw(key.as_bytes())
    }

    fn new_raw(key: &[u8]) -> Self {
        let mut k_block = [0u8; 64];
        if key.len() > 64 {
            let mut kh = Sha256::new();
            kh.update(key);
            let kd = kh.finalize();
            k_block[..32].copy_from_slice(&kd);
        } else {
            k_block[..key.len()].copy_from_slice(key);
        }
        let mut ipad_key = [0x36u8; 64];
        let mut opad_key = [0x5cu8; 64];
        for i in 0..64 {
            ipad_key[i] ^= k_block[i];
            opad_key[i] ^= k_block[i];
        }
        for b in &mut k_block {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        let mut inner = Sha256::new();
        inner.update(&ipad_key);
        for b in &mut ipad_key {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        Self { inner, opad_key }
    }

    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    #[inline]
    pub fn finalize(self) -> [u8; 32] {
        let inner_digest = self.inner.clone().finalize();
        let mut outer = Sha256::new();
        outer.update(&self.opad_key);
        outer.update(&inner_digest);
        outer.finalize()
    }
}

#[cfg(target_os = "macos")]
fn set_nocache(file: &File) {
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
    }
}

#[cfg(not(target_os = "macos"))]
fn set_nocache(_file: &File) {}

#[cfg(unix)]
fn verify_owner_and_non_writable_perms(meta: &fs::Metadata, label: &str) -> Result<(), IkvError> {
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        return Err(IkvError::InsecurePermissions(format!(
            "{label} is owned by uid {}, expected current uid {euid}",
            meta.uid()
        )));
    }
    let mode = meta.mode() & 0o777;
    if (mode & 0o022) != 0 {
        return Err(IkvError::InsecurePermissions(format!(
            "{label} has mode 0{mode:03o} (group- or world-writable paths are refused)"
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn verify_owner_and_non_writable_perms(_meta: &fs::Metadata, _label: &str) -> Result<(), IkvError> {
    Ok(())
}

pub(crate) trait PositionalRead {
    fn read_exact_at_pos(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
}

impl PositionalRead for File {
    #[inline]
    fn read_exact_at_pos(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.read_exact_at(buf, offset)
    }
}

#[derive(Debug)]
pub enum IkvError {
    Io(io::Error),
    BadFileType(String),
    InsecurePermissions(String),
    Truncated { len: u64, min_expected: u64 },
    BadMagic([u8; 8]),
    UnsupportedVersion(u32),
    BosStripInvalid { flags: u32, sink_prefix_tokens: u32 },
    SinkPrefixMismatch { expected: u64, got: u64 },
    InvalidKvb(u32),
    KvbMismatch { expected: u32, got: u32 },
    VocabMismatch { expected: u32, got: u32 },
    MppModeMismatch { expected_no_mpp: bool, got_no_mpp: bool },
    ModelFingerprintMismatch { expected: u64, got: u64 },
    AlignmentInvalid { field: &'static str, value: u64 },
    IncompatibleGeometry(String),
    LayoutInvalid(String),
    TokenOutOfBounds { index: usize, token: u32, vocab: u32 },
    ChecksumMismatch { context: &'static str },
    HmacMismatch { reason: &'static str },
    NamespaceMismatch { expected: u64, got: u64 },
    Quarantined,
}

impl fmt::Display for IkvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadFileType(msg) => write!(f, "rule file_type: {msg}"),
            Self::InsecurePermissions(msg) => write!(f, "rule permissions: {msg}"),
            Self::Truncated { len, min_expected } => {
                write!(f, "rule file_bounds: truncated .ikv file ({len} bytes, expected at least {min_expected} bytes)")
            }
            Self::BadMagic(m) => write!(f, "rule magic: invalid .ikv magic {m:?} (expected INKYIKV1)"),
            Self::UnsupportedVersion(v) => {
                write!(f, "rule version: unsupported .ikv version {v} (expected {IKV_VERSION})")
            }
            Self::BosStripInvalid { flags, sink_prefix_tokens } => write!(
                f,
                "rule bos_strip: invalid flags=0x{flags:x} sink_prefix_tokens={sink_prefix_tokens} (expected IKV_FLAG_SINK_STRIPPED and sink_prefix_tokens in 1..=1024)"
            ),
            Self::SinkPrefixMismatch { expected, got } => write!(
                f,
                "rule sink_prefix: server sink_prefix_hash=0x{expected:016x}, cartridge=0x{got:016x}"
            ),
            Self::InvalidKvb(kvb) => write!(f, "rule kvb: invalid .ikv kvb {kvb} (expected 1, 2, or 66)"),
            Self::KvbMismatch { expected, got } => {
                write!(f, "rule kvb_match: server expects kvb={expected}, cartridge has kvb={got}")
            }
            Self::VocabMismatch { expected, got } => {
                write!(f, "rule vocab_match: server expects model_vocab={expected}, cartridge has model_vocab={got}")
            }
            Self::MppModeMismatch { expected_no_mpp, got_no_mpp } => write!(
                f,
                "rule mpp_mode: server expects no_mpp={expected_no_mpp}, cartridge has no_mpp={got_no_mpp}"
            ),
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
            Self::HmacMismatch { reason } => {
                write!(f, "rule hmac: HMAC-SHA256 authentication failed ({reason})")
            }
            Self::NamespaceMismatch { expected, got } => {
                write!(f, "runtime namespace mismatch (expected {expected}, got {got})")
            }
            Self::Quarantined => write!(f, "cartridge quarantined after prior I/O or page-checksum failure"),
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
    pub sink_prefix_hash: u64,
    pub n_tokens: u64,
    pub n_full_slots: u32,
    pub n_swa_slots: u32,
    pub nkv: u32,
    pub hd: u32,
    pub page_toks: u32,
    pub source_name_len: u32,
    pub sink_prefix_tokens: u32,
    pub tokens_off: u64,
    pub tokens_len: u64,
    pub page_hashes_off: u64,
    pub page_hashes_len: u64,
    pub full_pages_off: u64,
    pub full_pages_len: u64,
    pub total_file_bytes: u64,
    pub file_sha256: [u8; 32],
    pub hmac_sha256: [u8; 32],
    pub source_name: String,
}

impl IkvHeader {
    #[inline]
    pub fn n_pages(&self) -> usize {
        (self.n_tokens as usize).div_ceil(BLOCK)
    }

    #[inline]
    pub fn no_mpp(&self) -> bool {
        (self.flags & IKV_FLAG_NO_MPP) != 0
    }

    #[inline]
    pub fn has_hmac(&self) -> bool {
        (self.flags & IKV_FLAG_HMAC_SHA256) != 0
    }

    #[inline]
    pub fn full_page_stride(&self) -> Result<usize, IkvError> {
        let mode = KvMode::from_kvb_tag(self.kvb).map_err(|_| IkvError::InvalidKvb(self.kvb))?;
        Ok(mode.stride_bytes(BlockKind::Full) as usize)
    }

    pub fn serialize_page(&self) -> Vec<u8> {
        let name_bytes = self.source_name.as_bytes();
        let name_len = name_bytes.len().min(MAX_SOURCE_NAME_BYTES);
        let page_len = align_up((FIXED_HEADER_BYTES + name_len) as u64, IKV_ALIGN) as usize;
        debug_assert_eq!(page_len, IKV_ALIGN as usize);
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
        put(&mut o, &self.sink_prefix_hash.to_le_bytes());
        put(&mut o, &self.n_tokens.to_le_bytes());
        put(&mut o, &self.n_full_slots.to_le_bytes());
        put(&mut o, &self.n_swa_slots.to_le_bytes());
        put(&mut o, &self.nkv.to_le_bytes());
        put(&mut o, &self.hd.to_le_bytes());
        put(&mut o, &self.page_toks.to_le_bytes());
        put(&mut o, &(name_len as u32).to_le_bytes());
        put(&mut o, &self.sink_prefix_tokens.to_le_bytes());
        put(&mut o, &0u32.to_le_bytes()); // _reserved_pad
        put(&mut o, &self.tokens_off.to_le_bytes());
        put(&mut o, &self.tokens_len.to_le_bytes());
        put(&mut o, &self.page_hashes_off.to_le_bytes());
        put(&mut o, &self.page_hashes_len.to_le_bytes());
        put(&mut o, &self.full_pages_off.to_le_bytes());
        put(&mut o, &self.full_pages_len.to_le_bytes());
        put(&mut o, &self.total_file_bytes.to_le_bytes());
        debug_assert_eq!(o, SHA256_FIELD_OFF);
        put(&mut o, &self.file_sha256);
        debug_assert_eq!(o, HMAC_FIELD_OFF);
        put(&mut o, &self.hmac_sha256);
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
        let _ = KvMode::from_kvb_tag(kvb).map_err(|_| IkvError::InvalidKvb(kvb))?;
        let model_vocab = rd_u32(&mut o);
        let model_fingerprint = rd_u64(&mut o);
        let sink_prefix_hash = rd_u64(&mut o);
        let n_tokens = rd_u64(&mut o);
        let n_full_slots = rd_u32(&mut o);
        let n_swa_slots = rd_u32(&mut o);
        let nkv = rd_u32(&mut o);
        let hd = rd_u32(&mut o);
        let page_toks = rd_u32(&mut o);
        let source_name_len = rd_u32(&mut o);
        let sink_prefix_tokens = rd_u32(&mut o);
        let reserved_pad = rd_u32(&mut o);
        let tokens_off = rd_u64(&mut o);
        let tokens_len = rd_u64(&mut o);
        let page_hashes_off = rd_u64(&mut o);
        let page_hashes_len = rd_u64(&mut o);
        let full_pages_off = rd_u64(&mut o);
        let full_pages_len = rd_u64(&mut o);
        let total_file_bytes = rd_u64(&mut o);
        debug_assert_eq!(o, SHA256_FIELD_OFF);
        let mut file_sha256 = [0u8; 32];
        file_sha256.copy_from_slice(&page[o..o + 32]);
        o += 32;
        debug_assert_eq!(o, HMAC_FIELD_OFF);
        let mut hmac_sha256 = [0u8; 32];
        hmac_sha256.copy_from_slice(&page[o..o + 32]);
        o += 32;
        debug_assert_eq!(o, FIXED_HEADER_BYTES);

        if (flags & !IKV_KNOWN_FLAGS) != 0
            || (flags & IKV_FLAG_SINK_STRIPPED) == 0
            || !(1..=1024).contains(&sink_prefix_tokens)
        {
            return Err(IkvError::BosStripInvalid { flags, sink_prefix_tokens });
        }
        let expected_sink_hash = canonical_sink_prefix_hash();
        if sink_prefix_hash != expected_sink_hash {
            return Err(IkvError::SinkPrefixMismatch { expected: expected_sink_hash, got: sink_prefix_hash });
        }
        if reserved_pad != 0 {
            return Err(IkvError::LayoutInvalid("non-zero header reserved field".into()));
        }
        if (flags & IKV_FLAG_HMAC_SHA256) == 0 && hmac_sha256 != [0u8; 32] {
            return Err(IkvError::LayoutInvalid("non-zero hmac_sha256 without IKV_FLAG_HMAC_SHA256".into()));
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
        debug_assert_eq!(hdr_end, IKV_ALIGN);
        let pad_check_end = page.len().min(hdr_end as usize);
        if page[name_end..pad_check_end].iter().any(|&b| b != 0) {
            return Err(IkvError::LayoutInvalid("non-zero header padding bytes".into()));
        }
        let n_pages = n_tokens.div_ceil(BLOCK as u64);
        let full_stride = KvMode::from_kvb_tag(kvb)
            .map_err(|_| IkvError::InvalidKvb(kvb))?
            .stride_bytes(BlockKind::Full);
        let expected_tokens_len = n_tokens
            .checked_mul(4)
            .ok_or_else(|| IkvError::LayoutInvalid("tokens_len overflow".into()))?;
        let expected_hashes_len = n_pages
            .checked_mul(32)
            .ok_or_else(|| IkvError::LayoutInvalid("page_hashes_len overflow".into()))?;
        let expected_full_len = n_pages
            .checked_mul(full_stride)
            .ok_or_else(|| IkvError::LayoutInvalid("full_pages_len overflow".into()))?;

        for (field, off) in [
            ("tokens_off", tokens_off),
            ("page_hashes_off", page_hashes_off),
            ("full_pages_off", full_pages_off),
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
            || total_file_bytes != align_up(full_pages_off + full_pages_len, IKV_ALIGN)
        {
            return Err(IkvError::LayoutInvalid(
                "section offsets or byte lengths do not match canonical 4096-aligned layout".into(),
            ));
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
            sink_prefix_hash,
            n_tokens,
            n_full_slots,
            n_swa_slots,
            nkv,
            hd,
            page_toks,
            source_name_len,
            sink_prefix_tokens,
            tokens_off,
            tokens_len,
            page_hashes_off,
            page_hashes_len,
            full_pages_off,
            full_pages_len,
            total_file_bytes,
            file_sha256,
            hmac_sha256,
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
    let mode = KvMode::from_kvb_tag(kvb).unwrap_or_else(|_| panic!("invalid kvb {kvb}"));
    assert!(src_ib + count <= BLOCK && dst_ib + count <= BLOCK, "in-block slice out of range");
    let row = mode.row_bytes() as usize;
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

/// Compatibility and authenticity requirements enforced at `.ikv` mount/inspect time.
#[derive(Clone, Default, Debug)]
pub struct IkvVerifyOpts<'a> {
    pub raw_sha256: Option<[u8; 32]>,
    pub expected_kvb: Option<u32>,
    pub expected_vocab: Option<u32>,
    pub expected_model_fp: Option<u64>,
    pub expected_no_mpp: Option<bool>,
    pub hmac_key: Option<&'a IkvHmacKey>,
    pub enforce_owner_perms: bool,
}

pub(crate) type ParsedIkvMeta = (IkvHeader, Vec<u32>, Vec<[u8; 32]>);

/// Single-pass TOCTOU-free `.ikv` reader, parser, and `SHA-256` / `HMAC-SHA256` verifier:
/// - Reads `[0 .. IKV_ALIGN)` once (`first_page`), `[IKV_ALIGN .. full_pages_off)` once (`meta_rest`),
///   and `[full_pages_off .. total_file_bytes)` once (`full_pages` + trailing pad).
/// - Parses `header`, `tokens`, and `page_hashes` **exclusively** from the exact in-memory slices fed
///   into `Sha256` and `HmacSha256` — never re-reading metadata bytes from disk after hashing.
pub(crate) fn verify_and_parse_single_pass<R: PositionalRead>(
    reader: &R,
    file_len: u64,
    opts: &IkvVerifyOpts<'_>,
) -> Result<ParsedIkvMeta, IkvError> {
    if file_len < IKV_ALIGN {
        return Err(IkvError::Truncated { len: file_len, min_expected: IKV_ALIGN });
    }
    let mut first_page = [0u8; IKV_ALIGN as usize];
    reader.read_exact_at_pos(&mut first_page, 0)?;
    let header = IkvHeader::deserialize(&first_page, file_len)?;

    if let Some(exp_kvb) = opts.expected_kvb {
        if header.kvb != exp_kvb {
            return Err(IkvError::KvbMismatch { expected: exp_kvb, got: header.kvb });
        }
    }
    if let Some(exp_vocab) = opts.expected_vocab {
        if header.model_vocab != exp_vocab {
            return Err(IkvError::VocabMismatch { expected: exp_vocab, got: header.model_vocab });
        }
    }
    if let Some(exp_no_mpp) = opts.expected_no_mpp {
        if header.no_mpp() != exp_no_mpp {
            return Err(IkvError::MppModeMismatch { expected_no_mpp: exp_no_mpp, got_no_mpp: header.no_mpp() });
        }
    }
    if let Some(exp_fp) = opts.expected_model_fp {
        if header.model_fingerprint != exp_fp {
            return Err(IkvError::ModelFingerprintMismatch {
                expected: exp_fp,
                got: header.model_fingerprint,
            });
        }
    }
    if opts.hmac_key.is_some() && !header.has_hmac() {
        return Err(IkvError::HmacMismatch { reason: "cartridge is unsigned (missing IKV_FLAG_HMAC_SHA256)" });
    }

    // Read `[tokens_off .. full_pages_off)` (`tokens`, `tokens_pad`, `page_hashes`, `page_hashes_pad`) ONCE.
    debug_assert_eq!(header.tokens_off, IKV_ALIGN);
    let meta_rest_len = (header.full_pages_off - header.tokens_off) as usize;
    let mut meta_rest = vec![0u8; meta_rest_len];
    reader.read_exact_at_pos(&mut meta_rest, header.tokens_off)?;

    let mut raw_sha = opts.raw_sha256.map(|_| {
        let mut sha = Sha256::new();
        sha.update(&first_page);
        sha.update(&meta_rest);
        sha
    });
    let mut hdr_for_hash = first_page;
    hdr_for_hash[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].fill(0);
    hdr_for_hash[HMAC_FIELD_OFF..HMAC_FIELD_OFF + 32].fill(0);

    let mut whole_sha = Sha256::new();
    let mut whole_hmac = opts.hmac_key.map(HmacSha256::new);
    whole_sha.update(&hdr_for_hash);
    whole_sha.update(&meta_rest);
    if let Some(hm) = whole_hmac.as_mut() {
        hm.update(&hdr_for_hash);
        hm.update(&meta_rest);
    }

    // Parse and validate `tokens`, `page_hashes`, and zeroed alignment pads strictly from `meta_rest`.
    let base = header.tokens_off;
    let tok_end_rel = header.tokens_len as usize;
    let ph_off_rel = (header.page_hashes_off - base) as usize;
    let ph_end_rel = ph_off_rel + (header.page_hashes_len as usize);

    if meta_rest[tok_end_rel..ph_off_rel].iter().any(|&b| b != 0) {
        return Err(IkvError::LayoutInvalid("non-zero padding bytes in tokens_pad".into()));
    }
    if meta_rest[ph_end_rel..].iter().any(|&b| b != 0) {
        return Err(IkvError::LayoutInvalid("non-zero padding bytes in page_hashes_pad".into()));
    }

    let n_tokens = header.n_tokens as usize;
    let mut tokens = Vec::with_capacity(n_tokens);
    for (idx, chunk) in meta_rest[..tok_end_rel].as_chunks::<4>().0.iter().enumerate() {
        let t = u32::from_le_bytes(*chunk);
        if t >= header.model_vocab {
            return Err(IkvError::TokenOutOfBounds { index: idx, token: t, vocab: header.model_vocab });
        }
        tokens.push(t);
    }

    let page_hashes: Vec<[u8; 32]> = meta_rest[ph_off_rel..ph_end_rel].as_chunks::<32>().0.to_vec();
    debug_assert_eq!(page_hashes.len(), header.n_pages());

    // Stream `[full_pages_off .. total_file_bytes)` ONCE, simultaneously checking per-page digests
    // against in-memory `page_hashes` and updating `whole_sha` + `whole_hmac`.
    let page_stride = header.full_page_stride()?;
    let mut page_buf = vec![0u8; page_stride];
    for (p, expected_ph) in page_hashes.iter().enumerate() {
        let off = header.full_pages_off + (p as u64) * (page_stride as u64);
        reader.read_exact_at_pos(&mut page_buf, off)?;
        whole_sha.update(&page_buf);
        if let Some(sha) = &mut raw_sha { sha.update(&page_buf); }
        if let Some(hm) = whole_hmac.as_mut() {
            hm.update(&page_buf);
        }
        let mut ph = Sha256::new();
        ph.update(&page_buf);
        let got_ph = ph.finalize();
        if !ct_eq_32(&got_ph, expected_ph) {
            return Err(IkvError::ChecksumMismatch { context: "full_page_sha256" });
        }
    }

    let mut cur = header.full_pages_off + header.full_pages_len;
    let mut tail_pad = [0u8; 4096];
    while cur < header.total_file_bytes {
        let n = ((header.total_file_bytes - cur) as usize).min(tail_pad.len());
        reader.read_exact_at_pos(&mut tail_pad[..n], cur)?;
        whole_sha.update(&tail_pad[..n]);
        if let Some(sha) = &mut raw_sha { sha.update(&tail_pad[..n]); }
        if let Some(hm) = whole_hmac.as_mut() {
            hm.update(&tail_pad[..n]);
        }
        if tail_pad[..n].iter().any(|&b| b != 0) {
            return Err(IkvError::LayoutInvalid("non-zero padding bytes in full_pages_pad".into()));
        }
        cur += n as u64;
    }

    if let (Some(sha), Some(pin)) = (raw_sha, opts.raw_sha256) {
        if !ct_eq_32(&sha.finalize(), &pin) {
            return Err(IkvError::ChecksumMismatch { context: "fixed .ikv raw file digest" });
        }
    }
    let computed_sha = whole_sha.finalize();
    if !ct_eq_32(&computed_sha, &header.file_sha256) {
        return Err(IkvError::ChecksumMismatch { context: "file_sha256" });
    }
    if let Some(hm) = whole_hmac {
        let computed_hmac = hm.finalize();
        if !ct_eq_32(&computed_hmac, &header.hmac_sha256) {
            return Err(IkvError::HmacMismatch { reason: "tag mismatch" });
        }
    }

    Ok((header, tokens, page_hashes))
}

/// Validated, mounted `.ikv` cartridge backed by an `F_NOCACHE` file descriptor.
/// Holds only lightweight token IDs and 32-byte page digests in RAM; `Full` K/V pages stay on SSD
/// and are read on demand via `F_NOCACHE` `pread` + per-page SHA-256 verification.
/// If any runtime page read or SHA-256 check fails, `quarantined` latches `true` permanently.
#[derive(Debug)]
pub struct MountedIkv {
    file: File,
    header: IkvHeader,
    tokens: Vec<u32>,
    page_hashes: Vec<[u8; 32]>,
    quarantined: AtomicBool,
}

impl MountedIkv {
    pub fn open_with_opts(path: &Path, opts: &IkvVerifyOpts<'_>) -> Result<Self, IkvError> {
        let sym_meta = fs::symlink_metadata(path)?;
        if sym_meta.file_type().is_symlink() {
            return Err(IkvError::BadFileType("refusing symlink .ikv file".into()));
        }
        if !sym_meta.is_file() {
            return Err(IkvError::BadFileType("path is not a regular file".into()));
        }
        if opts.enforce_owner_perms {
            verify_owner_and_non_writable_perms(&sym_meta, &path.display().to_string())?;
        }
        let file = {
            let mut open_opts = OpenOptions::new();
            open_opts.read(true);
            #[cfg(unix)]
            {
                open_opts.custom_flags(libc::O_NOFOLLOW);
            }
            open_opts.open(path)?
        };
        set_nocache(&file);
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(IkvError::BadFileType("opened descriptor is not a regular file".into()));
        }
        if opts.enforce_owner_perms {
            verify_owner_and_non_writable_perms(&meta, &path.display().to_string())?;
        }
        let (header, tokens, page_hashes) = verify_and_parse_single_pass(&file, meta.len(), opts)?;
        Ok(Self {
            file,
            header,
            tokens,
            page_hashes,
            quarantined: AtomicBool::new(false),
        })
    }

    pub fn open_verified(
        path: &Path,
        expected_kvb: Option<u32>,
        expected_vocab: Option<u32>,
        expected_model_fp: Option<u64>,
        expected_no_mpp: Option<bool>,
        hmac_key: Option<&IkvHmacKey>,
    ) -> Result<Self, IkvError> {
        Self::open_with_opts(
            path,
            &IkvVerifyOpts {
                raw_sha256: None,
                expected_kvb,
                expected_vocab,
                expected_model_fp,
                expected_no_mpp,
                hmac_key,
                enforce_owner_perms: false,
            },
        )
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

    #[inline]
    pub fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    /// Permanently quarantine this cartridge after a runtime I/O or page-checksum error.
    /// Returns `true` on the first `false -> true` transition.
    #[inline]
    pub fn quarantine(&self) -> bool {
        !self.quarantined.swap(true, Ordering::AcqRel)
    }

    /// Read one 4096-aligned `BlockKind::Full` page via `F_NOCACHE` `pread` and verify its SHA-256 digest.
    /// Immediately quarantines this cartridge on any I/O error or SHA-256 mismatch.
    pub fn read_verified_full_page(&self, page_idx: usize, dst: &mut [u8]) -> Result<(), IkvError> {
        if self.is_quarantined() {
            return Err(IkvError::Quarantined);
        }
        let stride = self.header.full_page_stride()?;
        if page_idx >= self.page_hashes.len() || dst.len() != stride {
            return Err(IkvError::LayoutInvalid(format!(
                "invalid page read idx={page_idx}/{} dst_len={}/{stride}",
                self.page_hashes.len(),
                dst.len()
            )));
        }
        let off = self.header.full_pages_off + (page_idx as u64) * (stride as u64);
        if let Err(e) = self.file.read_exact_at(dst, off) {
            self.quarantine();
            return Err(IkvError::Io(e));
        }
        let mut h = Sha256::new();
        h.update(dst);
        let got = h.finalize();
        if !ct_eq_32(&got, &self.page_hashes[page_idx]) {
            self.quarantine(); // MUTANT_ANCHOR_IKV_QUARANTINE
            return Err(IkvError::ChecksumMismatch { context: "runtime_pread_page" });
        }
        Ok(())
    }

    /// Populate `n_dst_blocks` contiguous `Full` slot buffers covering `[src_start .. src_start + n_dst_blocks * 64)`
    /// from this cartridge's verified `Full` pages at **any** aligned or unaligned `src_start`.
    /// Enforces `namespace == expected_namespace` and SHA-256-verifies EVERY required page BEFORE calling `write_block`
    /// (or progressively via `read_full_span_streaming` on the background staging worker).
    pub fn read_full_span_into_blocks(
        &self,
        namespace: u64,
        expected_namespace: u64,
        src_start: usize,
        n_dst_blocks: usize,
        mut write_block: impl FnMut(usize, &[u8]) -> Result<(), IkvError>,
    ) -> Result<(), IkvError> {
        if self.is_quarantined() {
            return Err(IkvError::Quarantined);
        }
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
        // so a corrupt page `k` quarantines and aborts BEFORE writing a single byte to any destination slot.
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

    /// Bounded-RAM streaming reader for the background `IkvStageWorker` (`O(1)` 2-page sliding window in RAM):
    /// enforces `namespace == expected_namespace`, reads and SHA-256-verifies at most two adjacent pages at a time,
    /// and yields one assembled 64-token `Full` block (`stride` bytes) per callback invocation without holding
    /// the entire span in host RAM.
    pub fn stream_full_span_blocks(
        &self,
        namespace: u64,
        expected_namespace: u64,
        src_start: usize,
        n_dst_blocks: usize,
        cancel: &AtomicBool,
        mut on_block: impl FnMut(usize, Vec<u8>) -> Result<(), IkvError>,
    ) -> Result<(), IkvError> {
        if self.is_quarantined() {
            return Err(IkvError::Quarantined);
        }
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
            for b in 0..n_dst_blocks {
                if cancel.load(Ordering::Acquire) {
                    return Ok(());
                }
                let mut page_buf = vec![0u8; stride];
                self.read_verified_full_page(base_page + b, &mut page_buf)?;
                on_block(b, page_buf)?;
            }
            return Ok(());
        }

        let rem = src_start % BLOCK;
        let first_part = BLOCK - rem;
        let start_page_idx = src_start / BLOCK;
        let mut prev_page = vec![0u8; stride];
        self.read_verified_full_page(start_page_idx, &mut prev_page)?;
        let mut next_page = vec![0u8; stride];
        for b in 0..n_dst_blocks {
            if cancel.load(Ordering::Acquire) {
                return Ok(());
            }
            self.read_verified_full_page(start_page_idx + b + 1, &mut next_page)?;
            let mut assembled = vec![0u8; stride];
            copy_full_block_rows(&prev_page, rem, &mut assembled, 0, first_part, kvb);
            copy_full_block_rows(&next_page, 0, &mut assembled, first_part, rem, kvb);
            std::mem::swap(&mut prev_page, &mut next_page);
            on_block(b, assembled)?;
        }
        Ok(())
    }
}

/// Startup catalog of validated, HMAC-authenticated `.ikv` cartridges for `inky serve --ikv-dir`,
/// indexed by 64-token rolling anchors for `O(1)` arbitrary-offset lookup in the server's default
/// shared cache namespace.
/// Fails closed if `--ikv-dir` or ANY entry in it is a symlink, subdirectory, non-`.ikv` file,
/// group/world-writable, owned by another UID, or violates format, alignment, BOS-strip, `SHA-256`,
/// `HMAC-SHA256`, `model_vocab`, `no_mpp`, `kvb`, or `model_fingerprint` rules.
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

    #[cfg(any(test, standalone_blocks))]
    pub fn load_dir(
        dir: &Path,
        expected_kvb: u32,
        expected_vocab: u32,
        expected_model_fp: u64,
        expected_no_mpp: bool,
        hmac_key: &IkvHmacKey,
    ) -> Result<Self, String> {
        Self::load_dir_optional_fp(
            dir,
            expected_kvb,
            expected_vocab,
            Some(expected_model_fp),
            expected_no_mpp,
            hmac_key,
        )
    }

    pub fn load_dir_optional_fp(
        dir: &Path,
        expected_kvb: u32,
        expected_vocab: u32,
        expected_model_fp: Option<u64>,
        expected_no_mpp: bool,
        hmac_key: &IkvHmacKey,
    ) -> Result<Self, String> {
        Self::load_dir_pinned(dir, expected_kvb, expected_vocab, expected_model_fp, expected_no_mpp, hmac_key, None)
    }

    pub fn load_dir_pinned(
        dir: &Path,
        expected_kvb: u32,
        expected_vocab: u32,
        expected_model_fp: Option<u64>,
        expected_no_mpp: bool,
        hmac_key: &IkvHmacKey,
        pin: Option<[u8; 32]>,
    ) -> Result<Self, String> {
        let sym_meta = fs::symlink_metadata(dir)
            .map_err(|e| format!("cannot access --ikv-dir {}: {e}", dir.display()))?;
        if sym_meta.file_type().is_symlink() {
            return Err(format!("rule file_type: refusing symlink --ikv-dir {}", dir.display()));
        }
        if !sym_meta.is_dir() {
            return Err(format!("--ikv-dir {} is not a directory", dir.display()));
        }
        verify_owner_and_non_writable_perms(&sym_meta, &format!("--ikv-dir {}", dir.display()))
            .map_err(|e| e.to_string())?;

        let ikv_paths = collect_ikv_files_strict(dir)?;
        if pin.is_some() && ikv_paths.len() != 1 {
            return Err("--fixed-stitch-donor requires exactly one .ikv file".into());
        }
        let verify_opts = IkvVerifyOpts {
            raw_sha256: pin,
            expected_kvb: Some(expected_kvb),
            expected_vocab: Some(expected_vocab),
            expected_model_fp,
            expected_no_mpp: Some(expected_no_mpp),
            hmac_key: Some(hmac_key),
            enforce_owner_perms: true,
        };
        let mut loaded = Vec::with_capacity(ikv_paths.len());
        for p in ikv_paths {
            let cart = MountedIkv::open_with_opts(&p, &verify_opts)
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
    pub fn quarantined_count(&self) -> u64 {
        self.cartridges.iter().filter(|c| c.is_quarantined()).count() as u64
    }

    #[inline]
    pub fn lookup_anchor(&self, hash64: u64) -> Option<&[(usize, u32)]> {
        self.anchors.get(&hash64).map(Vec::as_slice)
    }
}

/// Fail-closed flat directory reader for `--ikv-dir`:
/// - Never silently ignores `read_dir` errors, non-UTF8 names, symlinks, subdirectories, or unexpected files.
fn collect_ikv_files_strict(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("cannot read --ikv-dir {}: {e}", dir.display()))?;
    let mut entries = Vec::new();
    for item in rd {
        let entry = item.map_err(|e| format!("error reading entry in --ikv-dir {}: {e}", dir.display()))?;
        entries.push(entry.path());
    }
    entries.sort();
    let mut out = Vec::with_capacity(entries.len());
    for path in entries {
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("cannot stat {} in --ikv-dir: {e}", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!("rule file_type: refusing symlink {} in --ikv-dir", path.display()));
        }
        if meta.is_dir() {
            return Err(format!(
                "rule file_type: refusing subdirectory {} in --ikv-dir (expected flat directory of .ikv files)",
                path.display()
            ));
        }
        if !meta.is_file() {
            return Err(format!(
                "rule file_type: refusing non-regular entry {} in --ikv-dir",
                path.display()
            ));
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            return Err(format!(
                "rule file_type: refusing non-UTF-8 entry {:?} in --ikv-dir",
                path.file_name()
            ));
        };
        if !name.ends_with(".ikv") || name.starts_with('.') {
            return Err(format!(
                "rule file_type: refusing non-.ikv entry {} in --ikv-dir",
                path.display()
            ));
        }
        out.push(path);
    }
    Ok(out)
}

/// Write a complete, 4096-aligned, `SHA-256` (+ optional `HMAC-SHA256`) `.ikv` cartridge atomically to `out_path`.
#[allow(clippy::too_many_arguments)]
pub fn write_ikv_cartridge_raw(
    out_path: &Path,
    source_name: &str,
    kvb: u32,
    model_vocab: u32,
    model_fingerprint: u64,
    no_mpp: bool,
    sink_prefix_tokens: u32,
    tokens: &[u32],
    full_pages: &[Vec<u8>],
    hmac_key: Option<&IkvHmacKey>,
) -> Result<IkvHeader, String> {
    if KvMode::from_kvb_tag(kvb).is_err() {
        return Err(format!("invalid kvb {kvb} (expected 1, 2, or 66)"));
    }
    if model_vocab == 0 || model_vocab > 1_048_576 {
        return Err(format!("invalid model_vocab {model_vocab}"));
    }
    if !(1..=1024).contains(&sink_prefix_tokens) {
        return Err(format!("sink_prefix_tokens {sink_prefix_tokens} must be in 1..=1024"));
    }
    if tokens.is_empty() || (tokens.len() as u64) > MAX_CART_TOKENS {
        return Err(format!("invalid token count {} (must be in 1..={MAX_CART_TOKENS})", tokens.len()));
    }
    for (idx, &t) in tokens.iter().enumerate() {
        if t >= model_vocab {
            return Err(format!("token {t} at index {idx} >= model_vocab {model_vocab}"));
        }
    }
    let n_tokens = tokens.len() as u64;
    let n_pages = tokens.len().div_ceil(BLOCK);
    let full_stride = KvMode::from_kvb_tag(kvb)
        .map_err(|e| e.to_string())?
        .stride_bytes(BlockKind::Full) as usize;
    if full_pages.len() != n_pages || full_pages.iter().any(|p| p.len() != full_stride) {
        return Err("full_pages count or page stride mismatch".into());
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
    let total_file_bytes = align_up(full_pages_off + full_pages_len, IKV_ALIGN);

    let mut page_hashes = Vec::with_capacity(n_pages);
    for page in full_pages {
        let mut h = Sha256::new();
        h.update(page);
        page_hashes.push(h.finalize());
    }

    let mut flags = IKV_FLAG_SINK_STRIPPED;
    if hmac_key.is_some() {
        flags |= IKV_FLAG_HMAC_SHA256;
    }
    if no_mpp {
        flags |= IKV_FLAG_NO_MPP;
    }

    let mut header = IkvHeader {
        magic: IKV_MAGIC,
        version: IKV_VERSION,
        flags,
        kvb,
        model_vocab,
        model_fingerprint,
        sink_prefix_hash: canonical_sink_prefix_hash(),
        n_tokens,
        n_full_slots: FULL_PASSES as u32,
        n_swa_slots: WINDOW_PASSES as u32,
        nkv: NKV as u32,
        hd: HD as u32,
        page_toks: BLOCK as u32,
        source_name_len: clean_name_len as u32,
        sink_prefix_tokens,
        tokens_off,
        tokens_len,
        page_hashes_off,
        page_hashes_len,
        full_pages_off,
        full_pages_len,
        total_file_bytes,
        file_sha256: [0u8; 32],
        hmac_sha256: [0u8; 32],
        source_name: clean_name.to_string(),
    };

    // Compute whole-file SHA-256 and optional HMAC-SHA256 over the canonical stream
    // with both `file_sha256` and `hmac_sha256` zeroed.
    let zero_hdr_page = header.serialize_page();
    let mut whole_sha = Sha256::new();
    let mut whole_hmac = hmac_key.map(HmacSha256::new);
    let mut sim_pos = 0u64;
    let feed = |sha: &mut Sha256, hm: &mut Option<HmacSha256>, bytes: &[u8]| {
        sha.update(bytes);
        if let Some(h) = hm.as_mut() {
            h.update(bytes);
        }
    };
    let feed_zeros = |sha: &mut Sha256, hm: &mut Option<HmacSha256>, cur: &mut u64, target: u64| {
        static ZEROS: [u8; 4096] = [0u8; 4096];
        while *cur < target {
            let n = ((target - *cur) as usize).min(ZEROS.len());
            feed(sha, hm, &ZEROS[..n]);
            *cur += n as u64;
        }
    };

    feed(&mut whole_sha, &mut whole_hmac, &zero_hdr_page);
    sim_pos += zero_hdr_page.len() as u64;
    debug_assert_eq!(sim_pos, tokens_off);
    for &t in tokens {
        feed(&mut whole_sha, &mut whole_hmac, &t.to_le_bytes());
    }
    sim_pos += tokens_len;
    feed_zeros(&mut whole_sha, &mut whole_hmac, &mut sim_pos, page_hashes_off);
    for ph in &page_hashes {
        feed(&mut whole_sha, &mut whole_hmac, ph);
    }
    sim_pos += page_hashes_len;
    feed_zeros(&mut whole_sha, &mut whole_hmac, &mut sim_pos, full_pages_off);
    for page in full_pages {
        feed(&mut whole_sha, &mut whole_hmac, page);
    }
    sim_pos += full_pages_len;
    feed_zeros(&mut whole_sha, &mut whole_hmac, &mut sim_pos, total_file_bytes);

    header.file_sha256 = whole_sha.finalize();
    if let Some(hm) = whole_hmac {
        header.hmac_sha256 = hm.finalize();
    }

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
    pub hmac_verified: bool,
}

pub fn inspect_ikv_file(path: &Path, hmac_key: Option<&IkvHmacKey>) -> Result<IkvInspectReport, IkvError> {
    let cart = MountedIkv::open_verified(path, None, None, None, None, hmac_key)?;
    Ok(IkvInspectReport {
        path: path.to_path_buf(),
        hmac_verified: hmac_key.is_some(),
        header: cart.header,
        sha256_ok: true,
    })
}

pub fn print_inspect_report(rep: &IkvInspectReport) {
    let h = &rep.header;
    let kv_desc = match h.kvb {
        1 => "1 (kv8)",
        2 => "2 (fp16)",
        crate::blocks::KVB_KV4 => "66 (kv4)",
        _ => "unknown",
    };
    let mpp_desc = if h.no_mpp() { "no-mpp (Metal 3)" } else { "mpp (Metal 4)" };
    let sink_str = if (h.flags & IKV_FLAG_SINK_STRIPPED) != 0 {
        format!(
            "stripped ({} BOS sink-absorber tokens, hash 0x{:016x})",
            h.sink_prefix_tokens, h.sink_prefix_hash
        )
    } else {
        "none".to_string()
    };
    println!("File              : {}", rep.path.display());
    println!("Source            : {}", h.source_name);
    println!(
        "Format            : INKYIKV{} | kvb: {} | kernel: {} | alignment: {} B",
        h.version, kv_desc, mpp_desc, IKV_ALIGN
    );
    println!("Model Fingerprint : 0x{:016x} (vocab: {})", h.model_fingerprint, h.model_vocab);
    println!(
        "Tokens            : {} tokens ({} pages x {} tok) | sink prefix: {}",
        h.n_tokens,
        h.n_pages(),
        h.page_toks,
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
    ] {
        println!("  {name:<12}: off 0x{off:010x} | len {:>12} B", len);
    }
    println!(
        "SHA-256           : {} ({})",
        if rep.sha256_ok { "OK" } else { "FAILED" },
        hex_sha256(&h.file_sha256)
    );
    let hmac_status = if rep.hmac_verified {
        format!("VERIFIED ({})", hex_sha256(&h.hmac_sha256))
    } else if h.has_hmac() {
        format!("PRESENT (pass --ikv-key-env <NAME> to verify; tag {})", hex_sha256(&h.hmac_sha256))
    } else {
        "UNSIGNED".to_string()
    };
    println!("HMAC-SHA256       : {hmac_status}");
}

#[cfg(not(standalone_blocks))]
fn is_skipped_ext(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BINARY_EXTS.iter().any(|&e| e == lower)
}

#[cfg(not(standalone_blocks))]
fn collect_text_inputs(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, String, String)>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    let mut entries = Vec::new();
    for item in rd {
        let entry = item.map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
        entries.push(entry.path());
    }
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

/// Pack one file or every UTF-8 text file in a directory into HMAC-authenticated `.ikv` cartridge(s) using `Engine`.
#[cfg(all(test, not(standalone_blocks)))]
#[allow(clippy::too_many_arguments)]
pub fn pack_path(
    input: &Path,
    output: &Path,
    model_path: &str,
    ctx_override: Option<usize>,
    kv8: bool,
    no_mpp: bool,
    max_context_limit: usize,
    hmac_key: &IkvHmacKey,
) -> Result<Vec<IkvPackReport>, String> {
    let mode = if kv8 { KvMode::Kv8 } else { KvMode::Fp16 };
    pack_path_with_mode(
        input,
        output,
        model_path,
        ctx_override,
        mode,
        no_mpp,
        max_context_limit,
        hmac_key,
    )
}

/// The engine context `ikv pack` needs for a file of `file_tokens` tokens behind the `sink_tokens`-token sink
/// prefix: one free position after the last token, plus a block of slack wherever `max_context_limit` leaves
/// room for it. `Err` carries the largest file, in tokens, that fits below `max_context_limit`.
#[cfg(any(test, not(standalone_blocks)))]
fn pack_context_for(sink_tokens: usize, file_tokens: usize, max_context_limit: usize) -> Result<usize, usize> {
    let max_file_tokens = max_context_limit.saturating_sub(sink_tokens).saturating_sub(1);
    if file_tokens > max_file_tokens {
        return Err(max_file_tokens);
    }
    let total_len = sink_tokens + file_tokens;
    Ok(((total_len + BLOCK).div_ceil(BLOCK) * BLOCK).min(max_context_limit))
}

/// Pack one file or every UTF-8 text file in a directory into HMAC-authenticated `.ikv` cartridge(s)
/// using the explicit [`KvMode`] (`Fp16` `kvb=2`, `Kv8` `kvb=1`, or `Kv4` `kvb=66`).
#[cfg(not(standalone_blocks))]
#[allow(clippy::too_many_arguments)]
pub fn pack_path_with_mode(
    input: &Path,
    output: &Path,
    model_path: &str,
    ctx_override: Option<usize>,
    kv_mode: KvMode,
    no_mpp: bool,
    max_context_limit: usize,
    hmac_key: &IkvHmacKey,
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
        fs::create_dir_all(output).map_err(|e| format!("create_dir_all {}: {e}", output.display()))?;
        #[cfg(unix)]
        {
            let _ = fs::set_permissions(output, fs::Permissions::from_mode(0o700));
        }
        let mut collected = Vec::new();
        collect_text_inputs(input, input, &mut collected)?;
        if collected.is_empty() {
            return Err(format!("no non-empty UTF-8 text files found in {}", input.display()));
        }
        for (in_p, rel, text) in collected {
            let flat_stem = rel.replace('/', "__");
            let out_p = output.join(format!("{flat_stem}.ikv"));
            jobs.push((in_p, out_p, rel, text));
        }
    } else {
        return Err(format!("unsupported input path: {}", input.display()));
    }

    // Load GGUF + Tokenizer first so we can tokenize all inputs and size Engine context cleanly.
    let probe_prepared = Engine::prepare_model(model_path, 4096, LaneStore::Contiguous)
        .map_err(|e| format!("could not load {model_path}: {e}"))?;
    let tk = Tokenizer::try_load(&probe_prepared.g).map_err(|e| format!("could not load {model_path}: {e}"))?;
    drop(probe_prepared);

    let sink_toks = tk.encode(CANONICAL_SINK_PREFIX, true);
    if sink_toks.is_empty() {
        return Err("canonical sink prefix encoded to 0 tokens".into());
    }

    let mut tokenized_jobs = Vec::with_capacity(jobs.len());
    let mut max_needed_ctx = 4096usize;
    for (in_p, out_p, source_name, text) in jobs {
        // Plain-text BPE encoding (`parse_special = false`), matching `serve/prompt.rs` token-for-token.
        let file_toks = tk.encode(&text, false);
        if file_toks.is_empty() {
            return Err(format!("file {} tokenized to 0 tokens", in_p.display()));
        }
        if (file_toks.len() as u64) > MAX_CART_TOKENS {
            return Err(format!(
                "file {} ({} tokens) exceeds maximum .ikv token limit {MAX_CART_TOKENS}",
                in_p.display(),
                file_toks.len()
            ));
        }
        let total_len = sink_toks.len() + file_toks.len();
        let needed_ctx = pack_context_for(sink_toks.len(), file_toks.len(), max_context_limit).map_err(|max_file| {
            format!(
                "{} ({} tokens + {} prefix) exceeds max context {max_context_limit}: at most {max_file} file tokens fit",
                in_p.display(),
                file_toks.len(),
                sink_toks.len()
            )
        })?;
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
    crate::engine::KV8.store(kv_mode == KvMode::Kv8, Ordering::Relaxed);
    crate::engine::KV4.store(kv_mode == KvMode::Kv4, Ordering::Relaxed);
    crate::engine::DISABLE_MPP.store(no_mpp, Ordering::Relaxed);
    crate::engine::FULL_ATTN_BUDGET.store(0, Ordering::Relaxed);
    let chunk = Engine::prefill_chunk_for(eff_ctx)?;
    let force_pooled = std::env::var("INK_POOLED_IKV_PACK").is_ok_and(|v| !v.is_empty() && v != "0");
    let use_pooled = eff_ctx > crate::engine::MAX_CONTIGUOUS_CONTEXT || force_pooled;
    let store = if use_pooled { LaneStore::Pooled } else { LaneStore::Contiguous };
    let prepared =
        Engine::prepare_model(model_path, eff_ctx, store).map_err(|e| format!("could not load {model_path}: {e}"))?;
    let eng = prepared
        .into_engine_mode(kv_mode, chunk)
        .map_err(|e| format!("could not load {model_path}: {e}"))?;
    eng.tail.set(false);
    let eff_chunk = eng.chunk.min(4096);
    eng.ensure_batch(eff_chunk);
    if use_pooled {
        let want_full = eff_ctx.div_ceil(BLOCK).max(1);
        let want_win = crate::blocks::span_bound(eff_chunk.max(BLOCK))
            .max((crate::blocks::WINDOW / BLOCK) + 4)
            .max(32);
        let mut pools = eng.block_pool().borrow_mut();
        if pools.window.len() < want_win {
            let add = want_win - pools.window.len();
            pools
                .window
                .grow_by(add)
                .map_err(|e| format!("cannot allocate Window block pool for {eff_ctx} tokens: {e}"))?;
        }
        if pools.full.len() < want_full {
            let add = want_full - pools.full.len();
            pools
                .full
                .grow_by(add)
                .map_err(|e| format!("cannot allocate Full block pool for {eff_ctx} tokens: {e}"))?;
        }
    }
    let lane = if use_pooled { Lane::new_blocked(&eng, eff_ctx) } else { Lane::new(&eng) };
    let run = eng.on(&lane);
    let mut model_fingerprint = eng.persisted_model_fingerprint();
    if eng.kv4 {
        let kv4_digest = eng.kv4_codec_digest();
        model_fingerprint ^= u64::from_le_bytes(kv4_digest[0..8].try_into().unwrap());
    }
    let kvb = eng.kv_mode().kvb_tag();
    let effective_no_mpp = !eng.use_mpp;
    let full_stride = kv_mode.stride_bytes(BlockKind::Full) as usize;

    let mut reports = Vec::with_capacity(tokenized_jobs.len());
    for (in_p, out_p, source_name, file_toks) in tokenized_jobs {
        let p_len = sink_toks.len();
        let n_toks = file_toks.len();
        let total_len = p_len + n_toks;
        if lane.is_blocked() {
            lane.block_table()
                .borrow_mut()
                .clear_entries(&mut eng.block_pool().borrow_mut())
                .map_err(|e| format!("clear ikv block table: {e}"))?;
        }
        run.reset();
        if !lane.is_blocked() {
            run.reserve(total_len + 1, false);
        }
        run.try_set_tokens(0, &sink_toks)?;
        run.try_set_tokens(p_len, &file_toks)?;

        let t_pf = Instant::now();
        let mut off = 0usize;
        let mut win_retired_to = 0usize;
        while off < total_len {
            let t = (total_len - off).min(eff_chunk);
            if lane.is_blocked() {
                let lo_blk = off / BLOCK;
                let hi_blk = (off + t - 1) / BLOCK;
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = lane.block_table().borrow_mut();
                for b in lo_blk..=hi_blk {
                    let bi = crate::blocks::BlockIndex::new(b as u32);
                    for kind in [BlockKind::Full, BlockKind::Window] {
                        if tbl.get(kind, bi).map_err(|e| format!("block table get: {e}"))?.is_some() {
                            continue;
                        }
                        let pool = pools.of_mut(kind);
                        let slot = match pool.lowest_free() {
                            Some(s) => s,
                            None => pool.grow().map_err(|e| format!("grow {kind:?} pool in ikv pack: {e}"))?,
                        };
                        let _ = pool.take_unzeroed(slot).map_err(|e| format!("take_unzeroed {kind:?}: {e}"))?;
                        let gen = pool.record(slot).unwrap().generation();
                        tbl.fill(pool, bi, slot, gen).map_err(|e| format!("fill {kind:?} block {b}: {e}"))?;
                    }
                }
            }
            let cb = eng.gpu.cmd();
            eng.encode_spans(&cb, &[Span { lane: &lane, p0: off, t }], false, false);
            cb.commit();
            cb.waitUntilCompleted();
            crate::metal::wait_completed(&cb, "ikv pack prefill", off)?;
            off += t;
            if lane.is_blocked() {
                let lo_blk = (off - t) / BLOCK;
                let hi_blk = (off - 1) / BLOCK;
                let min_win_blk = off.saturating_sub(crate::blocks::WINDOW) / BLOCK;
                let mut pools = eng.block_pool().borrow_mut();
                let mut tbl = lane.block_table().borrow_mut();
                for b in lo_blk..=hi_blk {
                    let bi = crate::blocks::BlockIndex::new(b as u32);
                    let block_len = (off - b * BLOCK).min(BLOCK) as u32;
                    for kind in [BlockKind::Full, BlockKind::Window] {
                        if let Some(e) = tbl.get(kind, bi).unwrap() {
                            pools.of_mut(kind).record_mut(e.slot()).unwrap().set_length(block_len).unwrap();
                        }
                    }
                }
                for b in win_retired_to..min_win_blk {
                    let bi = crate::blocks::BlockIndex::new(b as u32);
                    if tbl.get(BlockKind::Window, bi).unwrap().is_some() {
                        tbl.clear_kind_entry(&mut pools.window, bi).unwrap();
                    }
                }
                if min_win_blk > win_retired_to {
                    win_retired_to = min_win_blk;
                }
            }
        }
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;

        let t_wr = Instant::now();
        let n_pages = n_toks.div_ceil(BLOCK);
        let mut pages = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let valid = (n_toks - p * BLOCK).min(BLOCK);
            let mut page = vec![0u8; full_stride];
            // Strip `p_len` BOS sink-absorber tokens by starting extraction at `p_len + p * BLOCK`.
            if lane.is_blocked() {
                run.extract_full_page_from_blocked_into(p_len + p * BLOCK, valid, &mut page);
            } else {
                run.extract_full_page_into(p_len + p * BLOCK, valid, &mut page);
            }
            pages.push(page);
        }
        if lane.is_blocked() {
            lane.block_table()
                .borrow_mut()
                .clear_entries(&mut eng.block_pool().borrow_mut())
                .map_err(|e| format!("clear ikv block table after job: {e}"))?;
        }

        let header = write_ikv_cartridge_raw(
            &out_p,
            &source_name,
            kvb,
            eng.n_vocab as u32,
            model_fingerprint,
            effective_no_mpp,
            p_len as u32,
            &file_toks,
            &pages,
            Some(hmac_key),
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
    use std::cell::RefCell;

    /// Scoped repo-local test scratch directory (`target/test-tmp/...`, `0700`) cleaned up on `Drop` even on panic.
    struct ScopedTestDir(PathBuf);

    impl ScopedTestDir {
        fn new(tag: &str) -> Self {
            let nonce = IKV_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join("test-tmp")
                .join(format!("ikv-{tag}-{}-{nonce}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            #[cfg(unix)]
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for ScopedTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn pack_context_reaches_the_context_limit() {
        let limit = 2_097_152usize;
        assert_eq!(MAX_CART_TOKENS, limit as u64);
        // Below the limit the context is the prefix and the file plus a block of slack, rounded up to a block.
        assert_eq!(pack_context_for(16, 1, limit), Ok(128));
        assert_eq!(pack_context_for(16, 100, limit), Ok(192));
        assert_eq!(pack_context_for(16, 112, limit), Ok(192));
        assert_eq!(pack_context_for(16, 113, limit), Ok(256));
        assert_eq!(pack_context_for(16, 262_000, limit), Ok(262_080));
        assert_eq!(pack_context_for(16, 262_001, limit), Ok(262_144));
        for sink in [1usize, 16, 63, 64, 65, 200] {
            // The largest file leaves exactly one free position in a context of `limit` tokens.
            let max_file = limit - sink - 1;
            assert_eq!(pack_context_for(sink, max_file, limit), Ok(limit), "sink {sink}");
            // A prefix and file that end on the last block boundary still take the last block.
            assert_eq!(pack_context_for(sink, limit - BLOCK - sink, limit), Ok(limit), "sink {sink}");
            assert_eq!(pack_context_for(sink, limit - BLOCK - sink - 1, limit), Ok(limit), "sink {sink}");
            assert_eq!(pack_context_for(sink, limit - 2 * BLOCK - sink, limit), Ok(limit - BLOCK), "sink {sink}");
            // One token more does not fit, and the refusal names the real ceiling.
            assert_eq!(pack_context_for(sink, max_file + 1, limit), Err(max_file), "sink {sink}");
            assert_eq!(pack_context_for(sink, limit, limit), Err(max_file), "sink {sink}");
            assert_eq!(pack_context_for(sink, usize::MAX, limit), Err(max_file), "sink {sink}");
        }
        // Every accepted context holds the prefix, the file and one more position, on a block boundary.
        for (sink, file) in [(16usize, 1usize), (16, 4000), (16, 262_127), (16, 1_048_576), (16, 2_097_135)] {
            let ctx = pack_context_for(sink, file, limit).unwrap();
            assert!(ctx > sink + file && ctx <= limit && ctx.is_multiple_of(BLOCK), "{sink} + {file} -> {ctx}");
        }
        assert_eq!(pack_context_for(16, 4000, 4096), Ok(4096));
        assert_eq!(pack_context_for(16, 4079, 4096), Ok(4096));
        assert_eq!(pack_context_for(16, 4080, 4096), Err(4079));
        assert_eq!(pack_context_for(16, 1, 16), Err(0));
    }

    fn test_hmac_key() -> IkvHmacKey {
        IkvHmacKey::from_bytes(b"unit-test-hmac-secret-key-never-logged").unwrap()
    }

    fn write_synthetic_cartridge_opts(
        path: &Path,
        kvb: u32,
        vocab: u32,
        model_fp: u64,
        no_mpp: bool,
        n_tokens: usize,
        hmac_key: Option<&IkvHmacKey>,
    ) -> (IkvHeader, Vec<u32>, Vec<Vec<u8>>) {
        let mode = KvMode::from_kvb_tag(kvb).unwrap();
        let stride = mode.stride_bytes(BlockKind::Full) as usize;
        let n_pages = n_tokens.div_ceil(BLOCK);
        let tokens: Vec<u32> = (0..n_tokens).map(|i| ((i * 31 + 7) % (vocab as usize)) as u32).collect();
        let mut pages = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            let mut page = vec![0u8; stride];
            let valid = (n_tokens - p * BLOCK).min(BLOCK);
            let row = mode.row_bytes() as usize;
            for pass in 0..FULL_PASSES {
                for (plane_i, plane) in [(0usize, Kv::Key), (1usize, Kv::Value)] {
                    for head in 0..NKV {
                        for ib in 0..valid {
                            let gpos = p * BLOCK + ib;
                            let off = if mode == KvMode::Kv4 {
                                crate::blocks::kv4_key_row(0, BlockKind::Full, pass as u32, plane, head as u32, ib as u32)
                                    .unwrap()
                                    .0 as usize
                            } else {
                                key_row(0, BlockKind::Full, kvb, pass as u32, plane, head as u32, ib as u32).unwrap()
                                    as usize
                            };
                            let tag = ((gpos * 131 + pass * 17 + plane_i * 7 + head * 3) & 0xFF) as u8;
                            page[off..off + row].fill(tag);
                        }
                    }
                }
            }
            pages.push(page);
        }
        let hdr = write_ikv_cartridge_raw(
            path,
            "src/synthetic.rs",
            kvb,
            vocab,
            model_fp,
            no_mpp,
            16,
            &tokens,
            &pages,
            hmac_key,
        )
        .unwrap();
        (hdr, tokens, pages)
    }

    fn resign_ikv_bytes(bytes: &mut [u8], hmac_key: Option<&IkvHmacKey>) {
        bytes[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].fill(0);
        bytes[HMAC_FIELD_OFF..HMAC_FIELD_OFF + 32].fill(0);
        let mut h = Sha256::new();
        h.update(bytes);
        let sha = h.finalize();
        let tag = hmac_key.map(|k| {
            let mut hm = HmacSha256::new(k);
            hm.update(bytes);
            hm.finalize()
        });
        bytes[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].copy_from_slice(&sha);
        if let Some(t) = tag {
            bytes[HMAC_FIELD_OFF..HMAC_FIELD_OFF + 32].copy_from_slice(&t);
        }
    }

    #[test]
    fn hmac_sha256_matches_rfc4231_vectors_and_redacts_secret_debug() {
        // RFC 4231 Test Case 1: 20-byte key 0x0b, data "Hi There" (exercises low-level RFC 2104 `new_raw`)
        let mut hm1 = HmacSha256::new_raw(&[0x0bu8; 20]);
        hm1.update(b"Hi There");
        assert_eq!(
            hex_sha256(&hm1.finalize()),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );

        // RFC 4231 Test Case 2: key "Jefe", data "what do ya want for nothing?"
        let mut hm2 = HmacSha256::new_raw(b"Jefe");
        hm2.update(b"what do ya want for nothing?");
        assert_eq!(
            hex_sha256(&hm2.finalize()),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 4231 Test Case 6: >64-byte (131-byte) key 0xaa (passes >= 32-byte `IkvHmacKey` check)
        let k6 = IkvHmacKey::from_bytes(&[0xaau8; 131]).unwrap();
        let mut hm6 = HmacSha256::new(&k6);
        hm6.update(b"Test Using Larger Than Block-Size Key - Hash Key First");
        assert_eq!(
            hex_sha256(&hm6.finalize()),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );

        // Enforce >= 32-byte minimum key length on `IkvHmacKey` (`from_bytes` and `from_env_with`)!
        assert!(IkvHmacKey::from_bytes(b"").unwrap_err().contains("at least 32 bytes"));
        assert!(IkvHmacKey::from_bytes(&[0x55u8; 31]).unwrap_err().contains("at least 32 bytes"));
        assert!(IkvHmacKey::from_bytes(&[0x55u8; 32]).is_ok());

        // Verify `Debug` and env-var errors NEVER leak a single character of the secret value!
        let secret = "TOP_SECRET_IKV_HMAC_VALUE_987654"; // 32 bytes
        assert_eq!(secret.len(), 32);
        let kr = IkvHmacKey::from_bytes(secret.as_bytes()).unwrap();
        let dbg = format!("{kr:?}");
        assert_eq!(dbg, "IkvHmacKey([REDACTED])");
        assert!(!dbg.contains("TOP_SECRET"));

        let short_secret = "TOP_SECRET_31_BYTES_DO_NOT_LEAK"; // 31 bytes
        assert_eq!(short_secret.len(), 31);
        for (var_name, res, expected_substr) in [
            ("MISSING_IKV_VAR", Err(std::env::VarError::NotPresent), "--ikv-key-env MISSING_IKV_VAR: variable is not set"),
            ("EMPTY_IKV_VAR", Ok(String::new()), "--ikv-key-env EMPTY_IKV_VAR must contain a nonempty key"),
            ("PADDED_IKV_VAR", Ok(format!(" {secret} ")), "--ikv-key-env PADDED_IKV_VAR must contain a nonempty key"),
            ("CTRL_IKV_VAR", Ok(format!("{secret}\n")), "--ikv-key-env CTRL_IKV_VAR must contain a nonempty key"),
            ("SHORT_IKV_VAR", Ok(short_secret.to_string()), "HMAC key in SHORT_IKV_VAR must be at least 32 bytes"),
            ("BAD_UTF8_IKV_VAR", Err(std::env::VarError::NotUnicode(secret.into())), "--ikv-key-env BAD_UTF8_IKV_VAR: variable must contain valid UTF-8"),
        ] {
            let err = IkvHmacKey::from_env_with("--ikv-key-env", var_name, |_| res.clone()).unwrap_err();
            assert!(err.contains(expected_substr), "{var_name}: {err}");
            assert!(!err.contains("TOP_SECRET"), "secret leaked in error for {var_name}: {err}");
        }
    }

    #[test]
    fn ikv_roundtrip_inspect_and_unaligned_span_assembly_match_metal_layout() {
        let dir = ScopedTestDir::new("roundtrip");
        let key = test_hmac_key();
        for kvb in [2u32, 1u32, crate::blocks::KVB_KV4] {
            let mode = KvMode::from_kvb_tag(kvb).unwrap();
            for &(pass, plane, head, ib) in &[
                (0u32, Kv::Key, 0u32, 0u32),
                (3u32, Kv::Value, 5u32, 19u32),
                (7u32, Kv::Key, 7u32, 63u32),
            ] {
                if mode == KvMode::Kv4 {
                    assert_eq!(
                        crate::blocks::kv4_key_row(0, BlockKind::Full, pass, plane, head, ib).unwrap().0,
                        crate::blocks::metal_in_slot_byte_offset_mode(BlockKind::Full, mode, pass, plane, head, ib)
                            .unwrap()
                    );
                } else {
                    assert_eq!(
                        key_row(0, BlockKind::Full, kvb, pass, plane, head, ib).unwrap(),
                        metal_in_slot_byte_offset(BlockKind::Full, kvb, pass, plane, head, ib).unwrap()
                    );
                }
            }

            let p = dir.path().join(format!("cart_kvb{kvb}.ikv"));
            let fp = 0xCAFE_BABE_1234_5678u64;
            let (hdr, toks, _pages) = write_synthetic_cartridge_opts(&p, kvb, 65536, fp, false, 200, Some(&key));
            assert_eq!(hdr.total_file_bytes % IKV_ALIGN, 0);
            assert_eq!(hdr.flags, IKV_FLAG_SINK_STRIPPED | IKV_FLAG_HMAC_SHA256);

            // Offline inspect works both without key (structural + SHA-256) and with key (+ HMAC).
            let rep_no_key = inspect_ikv_file(&p, None).unwrap();
            assert!(rep_no_key.sha256_ok && !rep_no_key.hmac_verified);
            let rep_key = inspect_ikv_file(&p, Some(&key)).unwrap();
            assert!(rep_key.sha256_ok && rep_key.hmac_verified);
            assert_eq!(rep_key.header, hdr);

            let cart = MountedIkv::open_verified(&p, Some(kvb), Some(65536), Some(fp), Some(false), Some(&key)).unwrap();
            assert_eq!(cart.tokens(), toks.as_slice());

            // Verify both `read_full_span_into_blocks` and bounded `stream_full_span_blocks` at unaligned `+19`!
            let src_start = 19usize;
            let n_blocks = 2usize;
            let mut out_blocks: Vec<Vec<u8>> = Vec::new();
            cart.read_full_span_into_blocks(0, 0, src_start, n_blocks, |_, bytes| {
                out_blocks.push(bytes.to_vec());
                Ok(())
            })
            .unwrap();
            let cancel = AtomicBool::new(false);
            let mut streamed_blocks: Vec<Vec<u8>> = Vec::new();
            cart.stream_full_span_blocks(0, 0, src_start, n_blocks, &cancel, |_, bytes| {
                streamed_blocks.push(bytes);
                Ok(())
            })
            .unwrap();
            assert_eq!(out_blocks, streamed_blocks);
            assert_eq!(out_blocks.len(), 2);

            let row = mode.row_bytes() as usize;
            for (b_idx, blk_bytes) in out_blocks.iter().enumerate() {
                for ib in 0..BLOCK {
                    let gpos = src_start + b_idx * BLOCK + ib;
                    for pass in 0..FULL_PASSES {
                        for (plane_i, plane) in [(0usize, Kv::Key), (1usize, Kv::Value)] {
                            for head in 0..NKV {
                                let off = if mode == KvMode::Kv4 {
                                    crate::blocks::kv4_key_row(
                                        0,
                                        BlockKind::Full,
                                        pass as u32,
                                        plane,
                                        head as u32,
                                        ib as u32,
                                    )
                                    .unwrap()
                                    .0 as usize
                                } else {
                                    key_row(0, BlockKind::Full, kvb, pass as u32, plane, head as u32, ib as u32)
                                        .unwrap() as usize
                                };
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
    }

    #[test]
    fn fixed_stitch_donor_verifies_raw_digest_and_exactly_one_signed_file() {
        let dir = ScopedTestDir::new("fixed");
        let key = test_hmac_key();
        let file = dir.path().join("one.ikv");
        let load = |pin| IkvCatalog::load_dir_pinned(dir.path(), 1, 65536, Some(99), false, &key, Some(pin));
        assert!(load([0; 32]).is_err());
        write_synthetic_cartridge_opts(&file, 1, 65536, 99, false, 64, Some(&key));
        let mut sha = Sha256::new();
        sha.update(&fs::read(&file).unwrap());
        let pin = sha.finalize();
        assert_eq!(load(pin).unwrap().len(), 1);
        assert!(load([0; 32]).unwrap_err().contains("fixed .ikv raw file digest"));
        fs::copy(&file, dir.path().join("two.ikv")).unwrap();
        assert!(load(pin).unwrap_err().contains("exactly one"));
    }

    #[test]
    fn ikv_single_pass_open_never_rereads_metadata_and_defeats_toctou_mutation() {
        struct SingleReadGuard {
            bytes: RefCell<Vec<u8>>,
            read_counts: RefCell<Vec<u8>>,
            mutate_tokens_after_meta_read: bool,
            corrupt_page_on_read: bool,
        }

        impl PositionalRead for SingleReadGuard {
            fn read_exact_at_pos(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
                let start = offset as usize;
                let end = start + buf.len();
                {
                    let mut counts = self.read_counts.borrow_mut();
                    for (idx, c) in counts[start..end].iter_mut().enumerate() {
                        *c += 1;
                        assert_eq!(
                            *c,
                            1,
                            "TOCTOU regression: byte {} was read more than once during open!",
                            start + idx
                        );
                    }
                }
                {
                    let mut data = self.bytes.borrow_mut();
                    if self.corrupt_page_on_read && start >= (3 * IKV_ALIGN as usize) {
                        data[start] ^= 0x55;
                    }
                    buf.copy_from_slice(&data[start..end]);
                    // Simulate an external writer mutating `header` and `tokens` right after `[0 .. full_pages_off)` was read!
                    if self.mutate_tokens_after_meta_read && start == IKV_ALIGN as usize {
                        data[IKV_ALIGN as usize..IKV_ALIGN as usize + 4].copy_from_slice(&999_999u32.to_le_bytes());
                    }
                }
                Ok(())
            }
        }

        let dir = ScopedTestDir::new("toctou");
        let key = test_hmac_key();
        let fp = 0x9988_7766_5544_3322u64;
        let p = dir.path().join("toctou.ikv");
        let (hdr, orig_toks, _) = write_synthetic_cartridge_opts(&p, 1, 65536, fp, false, 130, Some(&key));
        let raw = fs::read(&p).unwrap();

        let verify_opts = IkvVerifyOpts {
            raw_sha256: None,
            expected_kvb: Some(1),
            expected_vocab: Some(65536),
            expected_model_fp: Some(fp),
            expected_no_mpp: Some(false),
            hmac_key: Some(&key),
            enforce_owner_perms: false,
        };

        // 1. Prove every byte `[0 .. total_file_bytes)` is read AT MOST ONCE, and post-read disk mutation
        //    of `tokens` CANNOT inject unhashed token IDs (`999_999` >= vocab!) into the parsed `tokens` vec!
        let guard_ok = SingleReadGuard {
            bytes: RefCell::new(raw.clone()),
            read_counts: RefCell::new(vec![0u8; raw.len()]),
            mutate_tokens_after_meta_read: true,
            corrupt_page_on_read: false,
        };
        let (parsed_hdr, parsed_toks, _) =
            verify_and_parse_single_pass(&guard_ok, raw.len() as u64, &verify_opts).unwrap();
        assert_eq!(parsed_hdr, hdr);
        assert_eq!(parsed_toks, orig_toks, "parsed tokens must equal the exact hashed slice");
        assert!(guard_ok.read_counts.borrow().iter().all(|&c| c == 1), "every file byte must be read exactly once");

        // 2. Prove mid-stream `full_pages` mutation during open is caught immediately by single-pass SHA-256!
        let guard_corrupt = SingleReadGuard {
            bytes: RefCell::new(raw.clone()),
            read_counts: RefCell::new(vec![0u8; raw.len()]),
            mutate_tokens_after_meta_read: false,
            corrupt_page_on_read: true,
        };
        let err = verify_and_parse_single_pass(&guard_corrupt, raw.len() as u64, &verify_opts).unwrap_err();
        assert!(matches!(err, IkvError::ChecksumMismatch { .. }), "got: {err}");
    }

    #[test]
    fn ikv_rejects_every_non_conformant_cartridge_rule_and_enforces_strict_dir_walk() {
        let dir = ScopedTestDir::new("rejections");
        let key = test_hmac_key();
        let wrong_key = IkvHmacKey::from_bytes(b"different-hmac-key-never-logged-32b").unwrap();
        let fp = 0x1122_3344_5566_7788u64;
        let valid_path = dir.path().join("valid.ikv");
        let (hdr, _, _) = write_synthetic_cartridge_opts(&valid_path, 1, 65536, fp, false, 65, Some(&key));
        let orig_bytes = fs::read(&valid_path).unwrap();

        // 1. Magic (`rule magic`) & Version (`rule version`)
        let mut bm = orig_bytes.clone();
        bm[0] ^= 0xFF;
        let bad_magic = dir.path().join("bad_magic.ikv");
        fs::write(&bad_magic, &bm).unwrap();
        let e = inspect_ikv_file(&bad_magic, None).unwrap_err();
        assert!(matches!(e, IkvError::BadMagic(_)) && e.to_string().contains("rule magic"), "{e}");

        let mut bv = orig_bytes.clone();
        bv[8..12].copy_from_slice(&99u32.to_le_bytes());
        let bad_ver = dir.path().join("bad_ver.ikv");
        fs::write(&bad_ver, &bv).unwrap();
        let e = inspect_ikv_file(&bad_ver, None).unwrap_err();
        assert!(matches!(e, IkvError::UnsupportedVersion(99)) && e.to_string().contains("rule version"), "{e}");

        // v2.0.3 changed the prefill arithmetic, so a version-1 (v2.0.2 and earlier) cartridge is refused.
        assert_eq!(IKV_VERSION, 2);
        let mut v1 = orig_bytes.clone();
        v1[8..12].copy_from_slice(&1u32.to_le_bytes());
        let v1_path = dir.path().join("v1.ikv");
        fs::write(&v1_path, &v1).unwrap();
        let e = inspect_ikv_file(&v1_path, None).unwrap_err();
        assert!(matches!(e, IkvError::UnsupportedVersion(1)), "{e}");
        assert!(inspect_ikv_file(&valid_path, None).is_ok(), "a current-version cartridge must still open");

        // 2. BOS-strip (`rule bos_strip`) & sink-prefix version (`rule sink_prefix`)
        for (flags_val, sink_val) in [
            (0u32, 16u32),
            (0x80u32, 16u32),
            (IKV_FLAG_SINK_STRIPPED | IKV_FLAG_HMAC_SHA256, 0u32),
            (IKV_FLAG_SINK_STRIPPED | IKV_FLAG_HMAC_SHA256, 1025u32),
        ] {
            let mut b = orig_bytes.clone();
            b[12..16].copy_from_slice(&flags_val.to_le_bytes());
            b[72..76].copy_from_slice(&sink_val.to_le_bytes());
            let p = dir.path().join(format!("bad_bos_{flags_val}_{sink_val}.ikv"));
            fs::write(&p, &b).unwrap();
            let e = inspect_ikv_file(&p, None).unwrap_err();
            assert!(matches!(e, IkvError::BosStripInvalid { .. }) && e.to_string().contains("rule bos_strip"), "{e}");
        }
        let mut bad_sink_hash = orig_bytes.clone();
        bad_sink_hash[32..40].copy_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        let p_sh = dir.path().join("bad_sink_hash.ikv");
        fs::write(&p_sh, &bad_sink_hash).unwrap();
        let e = inspect_ikv_file(&p_sh, None).unwrap_err();
        assert!(matches!(e, IkvError::SinkPrefixMismatch { .. }) && e.to_string().contains("rule sink_prefix"), "{e}");

        // 3. `kvb`, `kvb_match`, `vocab_match` (#11), `mpp_mode` (#12), `model_fingerprint`
        for bad_kvb in [0u32, 3u32] {
            let mut b = orig_bytes.clone();
            b[16..20].copy_from_slice(&bad_kvb.to_le_bytes());
            let p = dir.path().join(format!("bad_kvb_{bad_kvb}.ikv"));
            fs::write(&p, &b).unwrap();
            let e = inspect_ikv_file(&p, None).unwrap_err();
            assert!(matches!(e, IkvError::InvalidKvb(_)) && e.to_string().contains("rule kvb"), "{e}");
        }
        let e = MountedIkv::open_verified(&valid_path, Some(2), Some(65536), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::KvbMismatch { expected: 2, got: 1 }) && e.to_string().contains("rule kvb_match"), "{e}");
        let e = MountedIkv::open_verified(&valid_path, Some(crate::blocks::KVB_KV4), Some(65536), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::KvbMismatch { expected: 66, got: 1 }) && e.to_string().contains("rule kvb_match"), "{e}");

        let e = MountedIkv::open_verified(&valid_path, Some(1), Some(32768), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::VocabMismatch { expected: 32768, got: 65536 }) && e.to_string().contains("rule vocab_match"), "{e}");

        let e = MountedIkv::open_verified(&valid_path, Some(1), Some(65536), Some(fp), Some(true), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::MppModeMismatch { expected_no_mpp: true, got_no_mpp: false }) && e.to_string().contains("rule mpp_mode"), "{e}");

        let e = MountedIkv::open_verified(&valid_path, Some(1), Some(65536), Some(fp ^ 1), Some(false), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::ModelFingerprintMismatch { .. }) && e.to_string().contains("rule model_fingerprint"), "{e}");

        // 4. HMAC-SHA256 (`rule hmac`): wrong key AND unsigned file rejected without leaking key bytes!
        let e = MountedIkv::open_verified(&valid_path, Some(1), Some(65536), Some(fp), Some(false), Some(&wrong_key)).unwrap_err();
        let es = e.to_string();
        assert!(matches!(e, IkvError::HmacMismatch { .. }) && es.contains("rule hmac"), "{es}");
        assert!(!es.contains("different-hmac-key") && !es.contains("unit-test-hmac"), "leaked key in error: {es}");

        let unsigned_path = dir.path().join("unsigned.ikv");
        let _ = write_synthetic_cartridge_opts(&unsigned_path, 1, 65536, fp, false, 65, None);
        let e = MountedIkv::open_verified(&unsigned_path, Some(1), Some(65536), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::HmacMismatch { .. }) && e.to_string().contains("rule hmac"), "{e}");

        // 5. Boundary checks (#13): `model_vocab == 0` and `n_tokens > 2^20` (`MAX_CART_TOKENS + 1`)
        let mut vocab_zero = orig_bytes.clone();
        vocab_zero[20..24].copy_from_slice(&0u32.to_le_bytes());
        let p_vz = dir.path().join("vocab_zero.ikv");
        fs::write(&p_vz, &vocab_zero).unwrap();
        let e = inspect_ikv_file(&p_vz, None).unwrap_err();
        assert!(matches!(e, IkvError::LayoutInvalid(_)) && e.to_string().contains("model_vocab=0"), "{e}");

        let mut too_many_toks = orig_bytes.clone();
        too_many_toks[40..48].copy_from_slice(&(MAX_CART_TOKENS + 1).to_le_bytes());
        let p_tmt = dir.path().join("too_many_toks.ikv");
        fs::write(&p_tmt, &too_many_toks).unwrap();
        let e = inspect_ikv_file(&p_tmt, None).unwrap_err();
        assert!(matches!(e, IkvError::LayoutInvalid(_)) && e.to_string().contains("invalid n_tokens="), "{e}");

        // 6. 4096-byte section alignment (`rule alignment_4096`)
        for (hdr_off, field_name) in [
            (80usize, "tokens_off"),
            (96usize, "page_hashes_off"),
            (112usize, "full_pages_off"),
            (128usize, "total_file_bytes"),
        ] {
            let mut b = orig_bytes.clone();
            let cur = u64::from_le_bytes(b[hdr_off..hdr_off + 8].try_into().unwrap());
            b[hdr_off..hdr_off + 8].copy_from_slice(&(cur + 64).to_le_bytes());
            let p = dir.path().join(format!("unaligned_{field_name}.ikv"));
            fs::write(&p, &b).unwrap();
            let e = inspect_ikv_file(&p, None).unwrap_err();
            assert!(
                matches!(e, IkvError::AlignmentInvalid { field, .. } if field == field_name)
                    && e.to_string().contains("rule alignment_4096"),
                "{field_name}: {e}"
            );
        }

        // 7. Geometry (`rule geometry`), truncation (`rule file_bounds`), SHA-256 (`rule sha256`), token bounds (`rule token_bounds`)
        let mut bad_geom = orig_bytes.clone();
        bad_geom[48..52].copy_from_slice(&7u32.to_le_bytes());
        let p_geom = dir.path().join("bad_geom.ikv");
        fs::write(&p_geom, &bad_geom).unwrap();
        let e = inspect_ikv_file(&p_geom, None).unwrap_err();
        assert!(matches!(e, IkvError::IncompatibleGeometry(_)) && e.to_string().contains("rule geometry"), "{e}");

        let p_trunc = dir.path().join("trunc.ikv");
        fs::write(&p_trunc, &orig_bytes[..orig_bytes.len() - 4096]).unwrap();
        let e = inspect_ikv_file(&p_trunc, None).unwrap_err();
        assert!(matches!(e, IkvError::Truncated { .. }) && e.to_string().contains("rule file_bounds"), "{e}");

        let mut corrupted = orig_bytes.clone();
        corrupted[hdr.full_pages_off as usize + 512] ^= 0x01;
        let p_corrupt = dir.path().join("corrupt_page.ikv");
        fs::write(&p_corrupt, &corrupted).unwrap();
        let e = MountedIkv::open_verified(&p_corrupt, Some(1), Some(65536), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(matches!(e, IkvError::ChecksumMismatch { .. }) && e.to_string().contains("rule sha256"), "{e}");

        let mut oob_bytes = orig_bytes.clone();
        let tok_pos = hdr.tokens_off as usize + 12;
        oob_bytes[tok_pos..tok_pos + 4].copy_from_slice(&65536u32.to_le_bytes());
        resign_ikv_bytes(&mut oob_bytes, Some(&key));
        let p_oob = dir.path().join("oob_token.ikv");
        fs::write(&p_oob, &oob_bytes).unwrap();
        let e = MountedIkv::open_verified(&p_oob, Some(1), Some(65536), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(
            matches!(e, IkvError::TokenOutOfBounds { index: 3, token: 65536, vocab: 65536 })
                && e.to_string().contains("rule token_bounds"),
            "{e}"
        );

        // 8. Strict `IkvCatalog::load_dir` directory walk & permissions (#1, #13):
        //    - Valid clean directory loads cleanly
        let clean_cat = ScopedTestDir::new("cat-clean");
        fs::copy(&valid_path, clean_cat.path().join("valid.ikv")).unwrap();
        #[cfg(unix)]
        fs::set_permissions(clean_cat.path().join("valid.ikv"), fs::Permissions::from_mode(0o600)).unwrap();
        let loaded = IkvCatalog::load_dir(clean_cat.path(), 1, 65536, fp, false, &key).unwrap();
        assert_eq!(loaded.len(), 1);

        //    - Unexpected non-.ikv file in `--ikv-dir` fails closed (zero silent skips!)
        let stray_dir = ScopedTestDir::new("cat-stray");
        fs::write(stray_dir.path().join("notes.txt"), b"stray").unwrap();
        let err = IkvCatalog::load_dir(stray_dir.path(), 1, 65536, fp, false, &key).unwrap_err();
        assert!(err.contains("rule file_type") && err.contains("notes.txt"), "{err}");

        //    - Subdirectory in `--ikv-dir` fails closed
        let sub_dir = ScopedTestDir::new("cat-sub");
        fs::create_dir_all(sub_dir.path().join("nested")).unwrap();
        let err = IkvCatalog::load_dir(sub_dir.path(), 1, 65536, fp, false, &key).unwrap_err();
        assert!(err.contains("rule file_type") && err.contains("subdirectory"), "{err}");

        #[cfg(unix)]
        {
            // - Symlink entry inside `--ikv-dir` fails closed
            let sym_dir = ScopedTestDir::new("cat-sym");
            std::os::unix::fs::symlink(&valid_path, sym_dir.path().join("link.ikv")).unwrap();
            let err = IkvCatalog::load_dir(sym_dir.path(), 1, 65536, fp, false, &key).unwrap_err();
            assert!(err.contains("rule file_type") && err.contains("symlink"), "{err}");

            // - World-writable `--ikv-dir` or `.ikv` file fails closed (`rule permissions`)
            let perm_dir = ScopedTestDir::new("cat-perm");
            let pf = perm_dir.path().join("valid.ikv");
            fs::copy(&valid_path, &pf).unwrap();
            fs::set_permissions(&pf, fs::Permissions::from_mode(0o666)).unwrap();
            let err = IkvCatalog::load_dir(perm_dir.path(), 1, 65536, fp, false, &key).unwrap_err();
            assert!(err.contains("rule permissions"), "{err}");
        }

        // 9. Cross-namespace `stream_full_span_blocks` refusal (`N1`):
        let mounted_valid =
            MountedIkv::open_verified(&valid_path, Some(1), Some(65536), Some(fp), Some(false), Some(&key)).unwrap();
        let cancel_ns = AtomicBool::new(false);
        let ns_err = mounted_valid
            .stream_full_span_blocks(7, 0, 0, 1, &cancel_ns, |_, _| Ok(()))
            .unwrap_err();
        assert!(matches!(ns_err, IkvError::NamespaceMismatch { expected: 0, got: 7 }), "{ns_err}");

        // 10. Explicit unkeyed SHA-256 forgery test (`N6`):
        //     Tamper a `full_pages` byte AND recompute both that page's `page_sha256` AND `header.file_sha256`
        //     WITHOUT knowing `key`. Unkeyed `inspect_ikv_file(..., None)` sees valid SHA-256s, while keyed
        //     `MountedIkv::open_verified` and `inspect_ikv_file(..., Some(&key))` MUST reject with `IkvError::HmacMismatch` (`rule hmac`)!
        let mut forged = orig_bytes.clone();
        let page0_off = hdr.full_pages_off as usize;
        let page_stride = hdr.full_page_stride().unwrap();
        forged[page0_off + 77] ^= 0xA5;
        let mut ph0 = Sha256::new();
        ph0.update(&forged[page0_off..page0_off + page_stride]);
        let new_page0_digest = ph0.finalize();
        let ph_off = hdr.page_hashes_off as usize;
        forged[ph_off..ph_off + 32].copy_from_slice(&new_page0_digest);
        // Recompute canonical `file_sha256` (`[SHA256_FIELD_OFF..HMAC_FIELD_OFF+32)` zeroed during hashing) without updating `hmac_sha256`!
        let saved_hmac: [u8; 32] = forged[HMAC_FIELD_OFF..HMAC_FIELD_OFF + 32].try_into().unwrap();
        forged[SHA256_FIELD_OFF..HMAC_FIELD_OFF + 32].fill(0);
        let mut fh = Sha256::new();
        fh.update(&forged);
        let new_file_sha = fh.finalize();
        forged[SHA256_FIELD_OFF..SHA256_FIELD_OFF + 32].copy_from_slice(&new_file_sha);
        forged[HMAC_FIELD_OFF..HMAC_FIELD_OFF + 32].copy_from_slice(&saved_hmac);

        let forged_path = dir.path().join("forged_rehashed.ikv");
        fs::write(&forged_path, &forged).unwrap();
        #[cfg(unix)]
        fs::set_permissions(&forged_path, fs::Permissions::from_mode(0o600)).unwrap();

        let unkeyed_inspect = inspect_ikv_file(&forged_path, None).unwrap();
        assert!(unkeyed_inspect.sha256_ok && !unkeyed_inspect.hmac_verified);

        let open_forged_err =
            MountedIkv::open_verified(&forged_path, Some(1), Some(65536), Some(fp), Some(false), Some(&key)).unwrap_err();
        assert!(
            matches!(open_forged_err, IkvError::HmacMismatch { .. }) && open_forged_err.to_string().contains("rule hmac"),
            "expected HmacMismatch on forged cartridge, got: {open_forged_err}"
        );
        let inspect_forged_err = inspect_ikv_file(&forged_path, Some(&key)).unwrap_err();
        assert!(
            matches!(inspect_forged_err, IkvError::HmacMismatch { .. })
                && inspect_forged_err.to_string().contains("rule hmac"),
            "expected HmacMismatch on keyed inspect of forged cartridge, got: {inspect_forged_err}"
        );
    }

        #[test]
    fn ikv_cartridge_distinguishes_all_effective_backends_precisions_and_legacy_untagged() {
        use crate::blocks::PrefillArithMode;
        let dir = ScopedTestDir::new("ikv-arith-fp");
        let key = IkvHmacKey::from_bytes(b"0123456789abcdef0123456789abcdef").unwrap();
        let raw_gguf_fp = 0x1122_3344_5566_7788u64;

        let legacy_cart = dir.path().join("legacy_untagged.ikv");
        write_synthetic_cartridge_opts(&legacy_cart, 2, 65536, raw_gguf_fp, false, 64, Some(&key));
        let v1_simd_cart = dir.path().join("v1_ambiguous_simd_fp16.ikv");
        write_synthetic_cartridge_opts(&v1_simd_cart, 2, 65536, raw_gguf_fp ^ 0x494E_4B59_534D_3233, false, 64, Some(&key));
        let v1_tc_cart = dir.path().join("v1_tc_fp16.ikv");
        write_synthetic_cartridge_opts(&v1_tc_cart, 2, 65536, raw_gguf_fp ^ 0x494E_4B59_5443_3233, false, 64, Some(&key));
        let v1_kv8_cart = dir.path().join("v1_ambiguous_simd_kv8.ikv");
        write_synthetic_cartridge_opts(&v1_kv8_cart, 1, 65536, raw_gguf_fp ^ 0x494E_4B59_534D_3233, false, 64, Some(&key));
        let legacy_kv8_cart = dir.path().join("legacy_untagged_kv8.ikv");
        write_synthetic_cartridge_opts(&legacy_kv8_cart, 1, 65536, raw_gguf_fp, false, 64, Some(&key));

        let mut mode_carts = Vec::new();
        for (idx, &mode) in PrefillArithMode::ALL.iter().enumerate() {
            let fp = mode.persisted_model_fingerprint(raw_gguf_fp);
            assert_ne!(fp, raw_gguf_fp, "{mode:?} tag must never be zero");
            let no_mpp = mode == PrefillArithMode::Metal3SimdF32;
            let p = dir.path().join(format!("mode_{idx}.ikv"));
            write_synthetic_cartridge_opts(&p, 2, 65536, fp, no_mpp, 64, Some(&key));
            mode_carts.push((mode, fp, no_mpp, p));
        }

        for (i, &(mode_i, fp_i, no_mpp_i, ref path_i)) in mode_carts.iter().enumerate() {
            // Same-backend open succeeds:
            assert!(
                MountedIkv::open_verified(path_i, Some(2), Some(65536), Some(fp_i), Some(no_mpp_i), Some(&key)).is_ok(),
                "same-backend open failed for {mode_i:?}"
            );
            // Legacy untagged and pre-backend-split v1-tagged cartridges (both FP16 kvb=2 and KV8 kvb=1) are rejected:
            for (kvb_expect, stale_cart) in [
                (2u32, &legacy_cart),
                (2u32, &v1_simd_cart),
                (2u32, &v1_tc_cart),
                (1u32, &v1_kv8_cart),
                (1u32, &legacy_kv8_cart),
            ] {
                let stale_err =
                    MountedIkv::open_verified(stale_cart, Some(kvb_expect), Some(65536), Some(fp_i), None, Some(&key))
                        .unwrap_err();
                assert!(
                    matches!(stale_err, IkvError::ModelFingerprintMismatch { .. })
                        && stale_err.to_string().contains("rule model_fingerprint"),
                    "expected ModelFingerprintMismatch for {} under {mode_i:?}, got: {stale_err}",
                    stale_cart.display()
                );
            }

            // Every other backend/precision cartridge is rejected in both directions:
            for (j, &(mode_j, fp_j, _no_mpp_j, ref path_j)) in mode_carts.iter().enumerate() {
                if i == j {
                    continue;
                }
                assert_ne!(fp_i, fp_j, "{mode_i:?} and {mode_j:?} fingerprints must differ");
                let err_fp =
                    MountedIkv::open_verified(path_j, Some(2), Some(65536), Some(fp_i), None, Some(&key)).unwrap_err();
                assert!(
                    matches!(err_fp, IkvError::ModelFingerprintMismatch { .. })
                        && err_fp.to_string().contains("rule model_fingerprint"),
                    "expected ModelFingerprintMismatch opening {mode_j:?} under {mode_i:?}, got: {err_fp}"
                );
            }
        }
    }
}
