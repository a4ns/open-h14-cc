//! Clean-room Apple H14G (M2 `T8112`) 5-op StencilANE Intermediate Representation.
//!
//! Defines the validated SSA graph IR, tensor/layout descriptors, exact IEEE-754
//! binary16 (`f16`) conversion & ULP utilities, and deterministic FP32 / simulated-FP16
//! reference evaluators for the 5 Week-4 StencilANE kill-gate operators:
//!
//! 1. **MatMul / Conv1x1** ([`H14Op::MatMulConv1x1`]): unifies transformer GEMM
//!    (`[B, H, M, K] x [B, H, K, N]`) and ANE-native 1x1 convolutions
//!    (`[B, C_in, H, W] -> [B, C_out, H, W]`) with FP32 MAC accumulation.
//! 2. **LayerNorm** ([`H14Op::LayerNorm`]): channel- or last-dimension mean/variance
//!    normalization (plus optional RMSNorm mode) with affine `gamma` / `beta`.
//! 3. **GELU / SiLU** ([`H14Op::Activation`]): exact/tanh GELU and SiLU (Swish)
//!    non-linearities with exact FP32, polynomial, or 256-segment ANE LUT modes.
//! 4. **Softmax** ([`H14Op::Softmax`]): numerically stable max-subtracted softmax
//!    along an explicit axis with optional scaling and causal upper-triangular masking.
//! 5. **ResidualAdd** ([`H14Op::ResidualAdd`]): scaled residual skip connection
//!    (`alpha * lhs + beta * rhs`) with in-place SRAM aliasing hints.
//!
//! **Hardware & memory invariants:**
//! - Zero external crate dependencies (`std` + `ane_abi` only, 100% safe Rust).
//! - Explicit [`MemorySpace`] forbids [`MemorySpace::AgxGpuVram`] (`0 B` AGX GPU VRAM).
//! - Enforces Apple H14G `64 B` row-stride alignment and `16 KiB` M2 host BO alignment.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use ane_abi::{DRM_ANE_MAX_BINDS, M2_PAGE_SIZE};

// ============================================================================
// Apple H14G (M2 ANE) layout & numeric constants
// ============================================================================

/// H14G ANE DMA row-stride alignment in bytes (`64 B` = 32 FP16 elements).
pub const H14_ROW_STRIDE_ALIGN: usize = 64;

/// Minimum H14G on-chip SRAM buffer alignment in bytes (`64 B`).
pub const H14_SRAM_ALIGN_BYTES: usize = 64;

/// Native H14G channel-tile vector granularity (`16` lanes).
pub const H14_CHANNEL_TILE_MIN: usize = 16;

/// Peak theoretical Apple M2 H14G 16-core ANE FP16 throughput (`15.8 TFLOPS`).
pub const H14_PEAK_FP16_TFLOPS: f64 = 15.8;

/// All five Week-4 StencilANE kill-gate opcodes.
pub const STENCIL_ANE_KILL_GATE_OPCODES: [OpOpcode; 5] = [
    OpOpcode::MatMulConv1x1,
    OpOpcode::LayerNorm,
    OpOpcode::Activation,
    OpOpcode::Softmax,
    OpOpcode::ResidualAdd,
];

/// Checked alignment upward to a power-of-two `align`.
#[must_use]
pub const fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Align `value` upward to a power-of-two `align` (saturating on overflow).
#[must_use]
pub const fn align_up(value: usize, align: usize) -> usize {
    match checked_align_up(value, align) {
        Some(v) => v,
        None => usize::MAX,
    }
}

// ============================================================================
// Exact IEEE-754 binary16 (FP16) conversion, error metrics & pure-Rust erf
// ============================================================================

/// Convert an IEEE-754 `f32` to IEEE-754 binary16 (`u16` bits) using exact
/// round-to-nearest-even (ties-to-even), preserving signed zero, subnormals,
/// infinities, and quiet NaNs.
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN.
        if frac == 0 {
            return sign | 0x7c00;
        }
        let payload = ((frac >> 13) as u16) | 0x0200; // quiet NaN
        return sign | 0x7c00 | payload;
    }

    // Unbiased exponent relative to f16 bias (15 vs f32 bias 127 => -112).
    let f16_exp = exp - 112;

    if f16_exp >= 31 {
        // Overflow to signed infinity.
        return sign | 0x7c00;
    }

    if f16_exp <= 0 {
        // Subnormal or underflow to signed zero.
        if f16_exp < -10 {
            return sign;
        }
        // Implicit leading 1 bit in mantissa.
        let mant = frac | 0x0080_0000;
        let shift = (14 - f16_exp) as u32; // 14..=24
        let shifted = mant >> shift;
        let remainder_mask = (1u32 << shift) - 1;
        let remainder = mant & remainder_mask;
        let half = 1u32 << (shift - 1);
        let round_up = remainder > half || (remainder == half && (shifted & 1) != 0);
        let result = shifted + u32::from(round_up);
        return sign | (result as u16);
    }

    // Normal binary16 number: round 23-bit mantissa to 10-bit mantissa (ties to even).
    let shifted_frac = frac >> 13;
    let remainder = frac & 0x1fff;
    let round_up = remainder > 0x1000 || (remainder == 0x1000 && (shifted_frac & 1) != 0);
    let rounded_mant = shifted_frac + u32::from(round_up);

    if rounded_mant == 0x0400 {
        // Mantissa overflow increments exponent (possibly into infinity).
        let next_exp = f16_exp + 1;
        if next_exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((next_exp as u16) << 10)
        }
    } else {
        sign | ((f16_exp as u16) << 10) | (rounded_mant as u16)
    }
}

/// Convert IEEE-754 binary16 (`u16` bits) exactly to IEEE-754 `f32`.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Normalize binary16 subnormal.
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        let f32_exp = (exp + 112) << 23;
        sign | f32_exp | (frac << 13)
    };

    f32::from_bits(f32_bits)
}

/// Round an `f32` through exact IEEE-754 binary16 and widen back to `f32`.
#[must_use]
pub fn quantize_f32_to_f16(value: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(value))
}

/// Compute the ordered ULP distance between two IEEE-754 binary16 bit patterns.
///
/// Returns `None` if either operand is NaN, or if one is infinite and they are not
/// identical infinities. Treats `+0.0` and `-0.0` as distance `0`.
#[must_use]
pub fn f16_ulp_distance(a_bits: u16, b_bits: u16) -> Option<u16> {
    let is_nan = |b: u16| (b & 0x7c00) == 0x7c00 && (b & 0x03ff) != 0;
    let is_inf = |b: u16| (b & 0x7fff) == 0x7c00;

    if is_nan(a_bits) || is_nan(b_bits) {
        return None;
    }
    if is_inf(a_bits) || is_inf(b_bits) {
        return if a_bits == b_bits { Some(0) } else { None };
    }
    if (a_bits & 0x7fff) == 0 && (b_bits & 0x7fff) == 0 {
        return Some(0);
    }

    let to_ordered = |b: u16| -> i32 {
        let mag = i32::from(b & 0x7fff);
        if (b & 0x8000) != 0 { -mag } else { mag }
    };
    let diff = (to_ordered(a_bits) - to_ordered(b_bits)).unsigned_abs();
    Some(diff as u16)
}

/// Compute the ordered ULP distance between two `f32` values (`None` on NaN/Inf mismatch).
#[must_use]
pub fn f32_ulp_distance(a: f32, b: f32) -> Option<u32> {
    if a.is_nan() || b.is_nan() {
        return None;
    }
    if a.is_infinite() || b.is_infinite() {
        return if a == b { Some(0) } else { None };
    }
    if a == 0.0 && b == 0.0 {
        return Some(0);
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits();
        let mag = i64::from(bits & 0x7fff_ffff);
        if (bits & 0x8000_0000) != 0 { -mag } else { mag }
    };
    Some((to_ordered(a) - to_ordered(b)).unsigned_abs() as u32)
}

/// Pack a slice of `f32` values into little-endian IEEE-754 binary16 bytes.
#[must_use]
pub fn pack_f32_slice_to_f16_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(2));
    for &v in values {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

/// Unpack little-endian IEEE-754 binary16 bytes into `f32` values.
pub fn unpack_f16_le_to_f32(bytes: &[u8]) -> Result<Vec<f32>, IrError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(IrError::InvalidAttribute {
            op: "unpack_f16_le_to_f32",
            detail: format!("byte slice length {} is not even", bytes.len()),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*chunk);
        out.push(f16_bits_to_f32(bits));
    }
    Ok(out)
}

/// Pack a slice of `f32` quantized integer values into little-endian 4-bit nibbles
/// (2 elements/byte: low nibble `[3:0]` = even index `2i`, high nibble `[7:4]` = odd index `2i+1`).
///
/// - `asymmetric == false` ([`DType::Int4Sym`]): rounds & clamps to `[-8, 7]` (4-bit two's complement).
/// - `asymmetric == true` ([`DType::UInt4Asym`]): rounds & clamps to `[0, 15]` (unsigned 4-bit).
#[must_use]
pub fn pack_f32_slice_to_int4_le(values: &[f32], asymmetric: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().div_ceil(2));
    let mut i = 0usize;
    while i < values.len() {
        let lo = encode_int4_nibble(values[i], asymmetric);
        let hi = if i + 1 < values.len() {
            encode_int4_nibble(values[i + 1], asymmetric)
        } else {
            0u8
        };
        out.push(lo | (hi << 4));
        i += 2;
    }
    out
}

#[inline]
fn encode_int4_nibble(value: f32, asymmetric: bool) -> u8 {
    if asymmetric {
        (value.round().clamp(0.0, 15.0) as u8) & 0x0f
    } else {
        ((value.round().clamp(-8.0, 7.0) as i8) as u8) & 0x0f
    }
}

#[inline]
fn decode_int4_nibble(nibble: u8, asymmetric: bool) -> f32 {
    let n = nibble & 0x0f;
    if asymmetric {
        f32::from(n)
    } else {
        // Sign-extend 4-bit two's complement (`0x8..=0xf` -> `-8..=-1`).
        f32::from(((n as i8) << 4) >> 4)
    }
}

/// Unpack `elem_count` little-endian 4-bit nibble-packed integers into `f32`.
///
/// Enforces exact byte length `ceil(elem_count / 2)` and zero high-nibble padding when `elem_count` is odd.
pub fn unpack_int4_le_to_f32(
    bytes: &[u8],
    elem_count: usize,
    asymmetric: bool,
) -> Result<Vec<f32>, IrError> {
    let expected_bytes = elem_count.div_ceil(2);
    if bytes.len() != expected_bytes {
        return Err(IrError::InvalidAttribute {
            op: "unpack_int4_le_to_f32",
            detail: format!(
                "expected {expected_bytes} packed bytes for {elem_count} int4 elems, got {}",
                bytes.len()
            ),
        });
    }
    if elem_count % 2 == 1
        && let Some(&last) = bytes.last()
        && (last >> 4) != 0
    {
        return Err(IrError::InvalidAttribute {
            op: "unpack_int4_le_to_f32",
            detail: "non-zero unused high nibble on odd int4 element count".to_string(),
        });
    }
    let mut out = Vec::with_capacity(elem_count);
    for (byte_idx, &b) in bytes.iter().enumerate() {
        let base = byte_idx * 2;
        out.push(decode_int4_nibble(b & 0x0f, asymmetric));
        if base + 1 < elem_count {
            out.push(decode_int4_nibble(b >> 4, asymmetric));
        }
    }
    Ok(out)
}

/// Pure-Rust error function `erf(x)` accurate to `< 1.5e-7` across all finite inputs
/// (zero `libm` dependency; uses power series near 0 and Abramowitz & Stegun 7.1.26).
#[must_use]
pub fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }

    if ax <= 1.25 {
        // Rapidly converging alternating Maclaurin series:
        // erf(x) = (2 / sqrt(pi)) * sum_{n=0..} (-1)^n x^(2n+1) / (n! * (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for n in 1..=28 {
            term *= -x2 / (n as f64);
            let contrib = term / ((2 * n + 1) as f64);
            sum += contrib;
            if contrib.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        return sign * (2.0 / core::f64::consts::PI.sqrt()) * sum;
    }

    // Abramowitz & Stegun 7.1.26 (|eps| <= 1.5e-7 everywhere, even better for ax > 1.25).
    const P: f64 = 0.3275911;
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;

    let t = 1.0 / (1.0 + P * ax);
    let poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    let y = 1.0 - poly * (-ax * ax).exp();
    sign * y
}

/// Summary numerical parity metrics comparing an actual output against a reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumericalParityMetrics {
    pub count: usize,
    pub max_abs_err: f32,
    pub max_rel_err: f32,
    pub rmse: f32,
    pub max_f16_ulp: u16,
    pub cosine_similarity: f64,
    pub all_finite: bool,
}

/// Compute numerical parity metrics between `actual` and `reference` slices.
pub fn compare_tensors_f32(
    actual: &[f32],
    reference: &[f32],
) -> Result<NumericalParityMetrics, IrError> {
    if actual.len() != reference.len() {
        return Err(IrError::ShapeMismatch {
            context: "compare_tensors_f32",
            detail: format!("length mismatch: actual={} vs reference={}", actual.len(), reference.len()),
        });
    }
    if actual.is_empty() {
        return Ok(NumericalParityMetrics {
            count: 0,
            max_abs_err: 0.0,
            max_rel_err: 0.0,
            rmse: 0.0,
            max_f16_ulp: 0,
            cosine_similarity: 1.0,
            all_finite: true,
        });
    }

    let mut max_abs_err = 0.0f32;
    let mut max_rel_err = 0.0f32;
    let mut sq_err_sum = 0.0f64;
    let mut max_f16_ulp = 0u16;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut all_finite = true;

    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            all_finite = false;
        }
        let abs_err = (a - r).abs();
        if abs_err > max_abs_err {
            max_abs_err = abs_err;
        }
        let denom = r.abs().max(1e-6);
        let rel_err = abs_err / denom;
        if rel_err > max_rel_err {
            max_rel_err = rel_err;
        }
        let d = f64::from(a) - f64::from(r);
        sq_err_sum += d * d;

        let a16 = f32_to_f16_bits(a);
        let r16 = f32_to_f16_bits(r);
        if let Some(ulp) = f16_ulp_distance(a16, r16) {
            if ulp > max_f16_ulp {
                max_f16_ulp = ulp;
            }
        } else {
            max_f16_ulp = u16::MAX;
        }

        let fa = f64::from(a);
        let fr = f64::from(r);
        dot += fa * fr;
        norm_a += fa * fa;
        norm_r += fr * fr;
    }

    let rmse = (sq_err_sum / (actual.len() as f64)).sqrt() as f32;
    let cosine_similarity = if norm_a == 0.0 && norm_r == 0.0 {
        1.0
    } else if norm_a == 0.0 || norm_r == 0.0 {
        0.0
    } else {
        dot / (norm_a.sqrt() * norm_r.sqrt())
    };

    Ok(NumericalParityMetrics {
        count: actual.len(),
        max_abs_err,
        max_rel_err,
        rmse,
        max_f16_ulp,
        cosine_similarity,
        all_finite,
    })
}

// ============================================================================
// Core IR Identifiers, Types, Shapes, Memory Spaces & Errors
// ============================================================================

/// Strongly typed SSA tensor identifier within an [`H14Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorId(pub u32);

/// Strongly typed topological operator identifier within an [`H14Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// Tensor element data type supported by H14G IR & reference evaluators.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// Native H14G IEEE-754 binary16 (`16 b`, `2 B`).
    Fp16 = 0,
    /// Host/reference/accumulator IEEE-754 binary32 (`32 b`, `4 B`).
    Fp32 = 1,
    /// Quantized signed 8-bit integer (`8 b`, `1 B`, `[-128, 127]`).
    Int8 = 2,
    /// Signed 4-bit symmetric two's-complement (`4 b`, `[-8, 7]`), 2 elems/byte LE nibble-packed:
    /// low nibble `[3:0]` = even index `2i`, high nibble `[7:4]` = odd index `2i + 1`.
    Int4Sym = 3,
    /// Unsigned 4-bit affine (`4 b`, `[0, 15]`) paired with per-group FP16 `(scale, neg_zp_scale)`,
    /// same LE nibble packing (`lo = 2i`, `hi = 2i + 1`).
    UInt4Asym = 4,
}

impl DType {
    /// Bit width per scalar element (`4`, `8`, `16`, or `32`).
    #[must_use]
    pub const fn bits_per_elem(self) -> usize {
        match self {
            Self::Fp16 => 16,
            Self::Fp32 => 32,
            Self::Int8 => 8,
            Self::Int4Sym | Self::UInt4Asym => 4,
        }
    }

    /// Returns `true` iff this dtype packs multiple elements per byte (`4 b`).
    #[must_use]
    pub const fn is_sub_byte(self) -> bool {
        matches!(self, Self::Int4Sym | Self::UInt4Asym)
    }

    /// Returns `true` iff this dtype is a 4-bit quantized weight representation.
    #[must_use]
    pub const fn is_quantized_int4(self) -> bool {
        matches!(self, Self::Int4Sym | Self::UInt4Asym)
    }

    /// Checked byte storage for `elems` elements (`ceil(elems / 2)` for 4-bit packed weights).
    #[must_use]
    pub const fn storage_bytes_for_elems(self, elems: usize) -> Option<usize> {
        match self {
            Self::Fp16 => elems.checked_mul(2),
            Self::Fp32 => elems.checked_mul(4),
            Self::Int8 => Some(elems),
            Self::Int4Sym | Self::UInt4Asym => match elems.checked_add(1) {
                Some(v) => Some(v / 2),
                None => None,
            },
        }
    }

    /// Element storage size in whole bytes (`1`, `2`, or `4`).
    ///
    /// For sub-byte 4-bit dtypes prefer [`Self::storage_bytes_for_elems`].
    #[must_use]
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::Fp16 => 2,
            Self::Fp32 => 4,
            Self::Int8 | Self::Int4Sym | Self::UInt4Asym => 1,
        }
    }

    /// Returns `true` iff this dtype executes natively in H14G ANE MAC/dequant/activation units.
    #[must_use]
    pub const fn is_ane_native(self) -> bool {
        matches!(
            self,
            Self::Fp16 | Self::Int8 | Self::Int4Sym | Self::UInt4Asym
        )
    }

    /// Convert raw opcode byte back to [`DType`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Fp16),
            1 => Some(Self::Fp32),
            2 => Some(Self::Int8),
            3 => Some(Self::Int4Sym),
            4 => Some(Self::UInt4Asym),
            _ => None,
        }
    }
}

/// Logical lifecycle role of a tensor inside an [`H14Graph`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryRole {
    /// External activation input bound via `DRM_IOCTL_ANE_EXEC`.
    GraphInput = 0,
    /// External activation output written back to host BO.
    GraphOutput = 1,
    /// Ephemeral intermediate activation residing solely in H14G SRAM.
    Activation = 2,
    /// Static weight / affine parameter tensor.
    Weight = 3,
    /// Op-local temporary reduction/accumulator scratchpad.
    Scratch = 4,
}

/// Physical memory domain of a tensor allocation.
///
/// **Invariant:** [`MemorySpace::AgxGpuVram`] is unconditionally rejected by both
/// [`H14Graph::validate`] and the SRAM tile scheduler (`0 B` AGX GPU VRAM).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemorySpace {
    /// Apple H14G on-chip SRAM (`<= 32 MiB`, `64 B` aligned).
    H14Sram = 0,
    /// Zero-copy `16 KiB`-aligned `DRM_IOCTL_ANE_BO_INIT` host RAM (`0%` GPU GEM).
    AneHostBo = 1,
    /// Forbidden Apple AGX / Honeykrisp GPU VRAM (must remain strictly `0 B`).
    AgxGpuVram = 2,
}

/// Canonical 4D Apple ANE tensor shape `[N, C, H, W]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorShape {
    /// Batch dimension `N`.
    pub n: usize,
    /// Channel / feature dimension `C`.
    pub c: usize,
    /// Spatial height (or attention head count `H`).
    pub h: usize,
    /// Spatial width (or sequence/inner dimension `W`).
    pub w: usize,
}

impl TensorShape {
    /// Construct a general 4D `[N, C, H, W]` shape.
    #[must_use]
    pub const fn nchw(n: usize, c: usize, h: usize, w: usize) -> Self {
        Self { n, c, h, w }
    }

    /// Construct an ANE channel-first 1D sequence tensor `[batch, channels, 1, seq_len]`.
    #[must_use]
    pub const fn seq_channels(batch: usize, channels: usize, seq_len: usize) -> Self {
        Self {
            n: batch,
            c: channels,
            h: 1,
            w: seq_len,
        }
    }

    /// Construct a `Conv1x1` weight tensor `[c_out, c_in, 1, 1]`.
    #[must_use]
    pub const fn conv1x1_weight(c_out: usize, c_in: usize) -> Self {
        Self {
            n: c_out,
            c: c_in,
            h: 1,
            w: 1,
        }
    }

    /// Construct a 1D per-channel parameter vector `[1, channels, 1, 1]`.
    #[must_use]
    pub const fn channel_vec(channels: usize) -> Self {
        Self {
            n: 1,
            c: channels,
            h: 1,
            w: 1,
        }
    }

    /// Construct a 2D row-major matrix `[1, 1, rows, cols]` for [`MatMulForm::MatMul`].
    #[must_use]
    pub const fn matrix2d(rows: usize, cols: usize) -> Self {
        Self {
            n: 1,
            c: 1,
            h: rows,
            w: cols,
        }
    }

    /// Construct a batched 2D matrix `[batch, heads, rows, cols]`.
    #[must_use]
    pub const fn batched_matrix(batch: usize, heads: usize, rows: usize, cols: usize) -> Self {
        Self {
            n: batch,
            c: heads,
            h: rows,
            w: cols,
        }
    }

    /// Return the 4 dimensions as `[N, C, H, W]`.
    #[must_use]
    pub const fn dims(self) -> [usize; 4] {
        [self.n, self.c, self.h, self.w]
    }

    /// Query the extent along `axis`.
    #[must_use]
    pub const fn dim(self, axis: TensorAxis) -> usize {
        match axis {
            TensorAxis::N => self.n,
            TensorAxis::C => self.c,
            TensorAxis::H => self.h,
            TensorAxis::W => self.w,
        }
    }

    /// Return a copy with `axis` replaced by `new_len`.
    #[must_use]
    pub const fn with_dim(mut self, axis: TensorAxis, new_len: usize) -> Self {
        match axis {
            TensorAxis::N => self.n = new_len,
            TensorAxis::C => self.c = new_len,
            TensorAxis::H => self.h = new_len,
            TensorAxis::W => self.w = new_len,
        }
        self
    }

    /// Returns `true` iff all 4 dimensions are strictly positive (`> 0`).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.n > 0 && self.c > 0 && self.h > 0 && self.w > 0
    }

    /// Checked total element count `N * C * H * W`.
    #[must_use]
    pub const fn numel(self) -> Option<usize> {
        let Some(nc) = self.n.checked_mul(self.c) else {
            return None;
        };
        let Some(nch) = nc.checked_mul(self.h) else {
            return None;
        };
        nch.checked_mul(self.w)
    }

    /// Checked dense (unpadded) byte footprint (supports sub-byte 4-bit packing).
    #[must_use]
    pub const fn dense_bytes(self, dtype: DType) -> Option<usize> {
        let Some(elems) = self.numel() else {
            return None;
        };
        dtype.storage_bytes_for_elems(elems)
    }

    /// Checked H14G `64 B`-aligned row stride (`storage_bytes(W, dtype)` rounded up to `64 B`).
    #[must_use]
    pub const fn row_stride_bytes(self, dtype: DType) -> Option<usize> {
        let Some(raw_row) = dtype.storage_bytes_for_elems(self.w) else {
            return None;
        };
        checked_align_up(raw_row, H14_ROW_STRIDE_ALIGN)
    }

    /// Checked H14G plane stride (`H * row_stride_bytes`).
    #[must_use]
    pub const fn plane_stride_bytes(self, dtype: DType) -> Option<usize> {
        let Some(row) = self.row_stride_bytes(dtype) else {
            return None;
        };
        self.h.checked_mul(row)
    }

    /// Checked H14G SRAM byte footprint with `64 B` inner-stride alignment.
    ///
    /// - For spatial tensors (`H > 1 || W > 1`), aligns each `W` row to `64 B`
    ///   (`N * C * H * align_up(storage_bytes(W, dtype), 64)`).
    /// - For packed `1x1` kernel / channel-vector tensors (`H == 1 && W == 1`, e.g.,
    ///   Conv1x1 weights `[C_out, C_in, 1, 1]` and affine vectors `[1, C, 1, 1]`),
    ///   packs along `C` (`N * align_up(storage_bytes(C, dtype), 64)`), avoiding 32x spatial bloat.
    #[must_use]
    pub const fn ane_padded_bytes(self, dtype: DType) -> Option<usize> {
        if self.h == 1 && self.w == 1 {
            let Some(raw_c) = dtype.storage_bytes_for_elems(self.c) else {
                return None;
            };
            let Some(c_stride) = checked_align_up(raw_c, H14_ROW_STRIDE_ALIGN) else {
                return None;
            };
            let Some(total) = self.n.checked_mul(c_stride) else {
                return None;
            };
            return checked_align_up(total, H14_SRAM_ALIGN_BYTES);
        }
        let Some(plane) = self.plane_stride_bytes(dtype) else {
            return None;
        };
        let Some(nc) = self.n.checked_mul(self.c) else {
            return None;
        };
        let Some(total) = nc.checked_mul(plane) else {
            return None;
        };
        checked_align_up(total, H14_SRAM_ALIGN_BYTES)
    }

    /// Checked `16 KiB` M2 page-aligned `DRM_IOCTL_ANE_BO_INIT` host buffer size.
    #[must_use]
    pub const fn host_bo_bytes(self, dtype: DType) -> Option<usize> {
        let Some(padded) = self.ane_padded_bytes(dtype) else {
            return None;
        };
        checked_align_up(padded, M2_PAGE_SIZE)
    }

    /// Linear NCHW flat index for `(n, c, h, w)`.
    #[must_use]
    pub const fn flat_index(self, n: usize, c: usize, h: usize, w: usize) -> usize {
        (((n * self.c + c) * self.h) + h) * self.w + w
    }
}

/// Axis selector on a 4D `[N, C, H, W]` tensor.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorAxis {
    N = 0,
    C = 1,
    H = 2,
    W = 3,
}

impl TensorAxis {
    /// Convert raw byte (`0..=3`) back to [`TensorAxis`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::N),
            1 => Some(Self::C),
            2 => Some(Self::H),
            3 => Some(Self::W),
            _ => None,
        }
    }
}

/// Canonical opcode byte for H14G IR operators (StencilANE core + Audio-DSP + FlashAttention-2 + W4A16).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OpOpcode {
    MatMulConv1x1 = 0x01,
    LayerNorm = 0x02,
    Activation = 0x03,
    Softmax = 0x04,
    ResidualAdd = 0x05,
    DepthwiseConv1d = 0x06,
    FlashAttention = 0x07,
    QuantizedMatMul = 0x08,
}

impl OpOpcode {
    /// Convert raw opcode byte back to [`OpOpcode`].
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0x01 => Some(Self::MatMulConv1x1),
            0x02 => Some(Self::LayerNorm),
            0x03 => Some(Self::Activation),
            0x04 => Some(Self::Softmax),
            0x05 => Some(Self::ResidualAdd),
            0x06 => Some(Self::DepthwiseConv1d),
            0x07 => Some(Self::FlashAttention),
            0x08 => Some(Self::QuantizedMatMul),
            _ => None,
        }
    }

    /// Human-readable mnemonic for disassemblers & diagnostics.
    #[must_use]
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::MatMulConv1x1 => "MATMUL_CONV1X1",
            Self::LayerNorm => "LAYERNORM",
            Self::Activation => "ACTIVATION",
            Self::Softmax => "SOFTMAX",
            Self::ResidualAdd => "RESIDUAL_ADD",
            Self::DepthwiseConv1d => "DEPTHWISE_CONV1D",
            Self::FlashAttention => "FLASH_ATTN",
            Self::QuantizedMatMul => "QUANT_MATMUL",
        }
    }
}

/// Lowering form for [`MatMulConv1x1Op`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatMulForm {
    /// Native ANE 1x1 convolution: `[B, C_in, H, W] * [C_out, C_in, 1, 1] -> [B, C_out, H, W]`.
    Conv1x1 = 0,
    /// Batched 2D matrix multiply: `[B, H, M, K] * [B|1, H|1, K, N] -> [B, H, M, N]`.
    MatMul = 1,
}

impl MatMulForm {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Conv1x1),
            1 => Some(Self::MatMul),
            _ => None,
        }
    }
}

/// Extracted canonical GEMM dimensions `{ batch, m, k, n }` for any [`MatMulConv1x1Op`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatMulDims {
    pub batch: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

/// Activation variant for [`ActivationOp`] (GELU exact, GELU tanh, SiLU/Swish, ReLU, or Sigmoid).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationKind {
    /// Exact Gaussian Error Linear Unit: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    GeluExact = 0,
    /// Hendrycks tanh GELU: `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
    GeluTanh = 1,
    /// Sigmoid Linear Unit (Swish-1): `x / (1 + exp(-x))`.
    Silu = 2,
    /// Rectified Linear Unit: `max(0.0, x)`.
    Relu = 3,
    /// Logistic Sigmoid: `1 / (1 + exp(-x))` (ideal ratio mask / neural VAD gate).
    Sigmoid = 4,
}

impl ActivationKind {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::GeluExact),
            1 => Some(Self::GeluTanh),
            2 => Some(Self::Silu),
            3 => Some(Self::Relu),
            4 => Some(Self::Sigmoid),
            _ => None,
        }
    }
}

/// Hardware approximation mode for [`ActivationOp`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationApprox {
    /// Reference FP32 analytic evaluation.
    ExactFp32 = 0,
    /// Fast tanh/polynomial evaluation matching fused ANE ALU path.
    PolyTanh = 1,
    /// 256-segment piecewise linear LUT (`[-6, 6]` GELU, `[-11, 11]` SiLU) matching H14G LUT engine.
    AneLut256 = 2,
}

impl ActivationApprox {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::ExactFp32),
            1 => Some(Self::PolyTanh),
            2 => Some(Self::AneLut256),
            _ => None,
        }
    }
}

// ============================================================================
// The 5 Week-4 StencilANE Kill-Gate Operator Payloads
// ============================================================================

/// Operator 1: Unified `MatMul` / `Conv1x1` MAC projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatMulConv1x1Op {
    pub form: MatMulForm,
    pub input: TensorId,
    pub weight: TensorId,
    pub bias: Option<TensorId>,
    pub output: TensorId,
    /// For [`MatMulForm::MatMul`]: when `true`, weight has shape `[.., N, K]` (transposed RHS).
    /// Ignored for [`MatMulForm::Conv1x1`] (weights are always `[C_out, C_in, 1, 1]`).
    pub transpose_rhs: bool,
    /// Optional scalar multiplier applied to the matrix product (default `1.0`).
    pub weight_scale: f32,
    /// Accumulate dot products in FP32 before rounding to output dtype (H14G native).
    pub accumulate_fp32: bool,
}

/// Operator 2: `LayerNorm` (or `RMSNorm` when `rms_norm == true`) with optional affine transform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerNormOp {
    pub input: TensorId,
    pub gamma: Option<TensorId>,
    pub beta: Option<TensorId>,
    pub output: TensorId,
    pub axis: TensorAxis,
    pub eps: f32,
    pub rms_norm: bool,
}

/// Operator 3: Elementwise `GELU` / `SiLU` non-linearity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActivationOp {
    pub kind: ActivationKind,
    pub approx: ActivationApprox,
    pub input: TensorId,
    pub output: TensorId,
}

/// Operator 4: Numerically stable `Softmax` along `axis` with optional scaling & causal mask.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftmaxOp {
    pub input: TensorId,
    pub output: TensorId,
    pub axis: TensorAxis,
    pub scale: f32,
    /// When `true` and `axis == TensorAxis::W`, masks positions `w > h` to `-inf`.
    pub causal_mask: bool,
}

/// Operator 5: Scaled `ResidualAdd` (`alpha * lhs + beta * rhs`) with in-place alias hint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualAddOp {
    pub lhs: TensorId,
    pub rhs: TensorId,
    pub output: TensorId,
    pub alpha: f32,
    pub beta: f32,
    /// Hint to the SRAM tile allocator that `output` may alias `lhs` when `lhs` dies here.
    pub allow_inplace_lhs: bool,
}

/// Operator 6: Per-channel temporal/spectral 1D Depthwise Convolution along `W`.
///
/// Layout: `input [N, C, H, W_in] * weight [C, 1, 1, K] (+ bias [1, C, 1, 1]) -> output [N, C, H, W_out]`.
/// When `causal == true`, applies `padding` zeros exclusively on the left (zero future lookahead,
/// ideal for real-time 16 kHz / 20 ms streaming audio DSP). When `causal == false`, applies
/// symmetric `padding` on both left and right.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthwiseConv1dOp {
    pub input: TensorId,
    pub weight: TensorId,
    pub bias: Option<TensorId>,
    pub output: TensorId,
    pub kernel_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub causal: bool,
    pub accumulate_fp32: bool,
}

/// Compute output width `W_out` for a 1D depthwise convolution.
#[must_use]
pub const fn depthwise_conv1d_out_len(
    w_in: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    causal: bool,
) -> Option<usize> {
    if w_in == 0 || kernel_size == 0 || stride == 0 || dilation == 0 {
        return None;
    }
    let Some(k_minus_1) = kernel_size.checked_sub(1) else {
        return None;
    };
    let Some(dilated_span) = k_minus_1.checked_mul(dilation) else {
        return None;
    };
    let Some(eff_k) = dilated_span.checked_add(1) else {
        return None;
    };
    let total_pad = if causal {
        padding
    } else {
        let Some(p2) = padding.checked_mul(2) else {
            return None;
        };
        p2
    };
    let Some(padded_w) = w_in.checked_add(total_pad) else {
        return None;
    };
    if padded_w < eff_k {
        return None;
    }
    Some((padded_w - eff_k) / stride + 1)
}

/// Masking pattern for fused [`FlashAttentionOp`] (`0x07`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionMaskKind {
    /// Bidirectional full attention (Whisper Encoder self-attn & Decoder cross-attn).
    None = 0,
    /// Lower-triangular causal mask (`kv_pos <= q_pos + (S_kv - S_q)`, Whisper Decoder self-attn).
    Causal = 1,
    /// Causal sliding window (`q_pos + (S_kv - S_q) - window < kv_pos <= q_pos + (S_kv - S_q)`).
    SlidingWindow = 2,
    /// Chunk-causal block attention (`kv_pos < ((q_pos / chunk) + 1) * chunk`, Streaming Conformer).
    ChunkCausal = 3,
}

impl AttentionMaskKind {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Causal),
            2 => Some(Self::SlidingWindow),
            3 => Some(Self::ChunkCausal),
            _ => None,
        }
    }
}

/// Evaluate whether key/value position `kv_pos` is masked out for query position `q_pos`.
#[must_use]
pub const fn flash_attention_is_masked(
    mask: AttentionMaskKind,
    q_pos: usize,
    kv_pos: usize,
    s_q: usize,
    s_kv: usize,
    window_or_chunk_size: u16,
) -> bool {
    match mask {
        AttentionMaskKind::None => false,
        AttentionMaskKind::Causal => {
            let q_abs = q_pos + s_kv.saturating_sub(s_q);
            kv_pos > q_abs
        }
        AttentionMaskKind::SlidingWindow => {
            let q_abs = q_pos + s_kv.saturating_sub(s_q);
            let w = window_or_chunk_size as usize;
            kv_pos > q_abs || kv_pos.saturating_add(w) <= q_abs
        }
        AttentionMaskKind::ChunkCausal => {
            let c = window_or_chunk_size as usize;
            if c == 0 {
                return false;
            }
            let chunk_end = (q_pos / c).saturating_add(1).saturating_mul(c);
            kv_pos >= chunk_end
        }
    }
}

/// Analytic ALiBi head slope `2^(-8 * (h + 1) / H_q)` for query head `h` of `h_q`.
#[must_use]
pub fn flash_attention_alibi_slope(head_idx: usize, h_q: usize) -> f64 {
    2.0_f64.powf(-8.0 * ((head_idx + 1) as f64) / (h_q.max(1) as f64))
}

/// Exact `64 B`-aligned sub-buffer layout of [`FlashAttentionOp`]'s FP32 online-softmax scratchpad.
///
/// Shared verbatim across `h14_ir.rs`, `tile_scheduler.rs`, `hwx_emit.rs`, `sim.rs`, and `smt_export.rs`
/// so all 4 sub-arenas (`O_acc`, `m_i`, `l_i`, `S_tile`) are byte-exact and provably disjoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FlashAttentionScratchLayout {
    pub off_o_acc: usize,
    pub len_o_acc: usize,
    pub off_m: usize,
    pub len_m: usize,
    pub off_l: usize,
    pub len_l: usize,
    pub off_s: usize,
    pub len_s: usize,
    pub total_bytes: usize,
}

/// Compute exact `64 B`-aligned sub-offsets for `(O_acc, m_i, l_i, S_tile)` inside FlashAttention scratch.
///
/// `bh_g = batch * h_g` is the number of active `(batch, query_head)` slices in the tile.
#[must_use]
pub const fn flash_attention_scratch_layout(
    bh_g: usize,
    b_r: usize,
    b_c: usize,
    d_head: usize,
) -> Option<FlashAttentionScratchLayout> {
    if bh_g == 0 || b_r == 0 || b_c == 0 || d_head == 0 {
        return None;
    }
    let Some(d_f32) = d_head.checked_mul(4) else {
        return None;
    };
    let Some(o_row) = checked_align_up(d_f32, H14_SRAM_ALIGN_BYTES) else {
        return None;
    };
    let Some(bh_br) = bh_g.checked_mul(b_r) else {
        return None;
    };
    let Some(o_raw) = bh_br.checked_mul(o_row) else {
        return None;
    };
    let Some(len_o_acc) = checked_align_up(o_raw, H14_SRAM_ALIGN_BYTES) else {
        return None;
    };

    let Some(br_f32) = b_r.checked_mul(4) else {
        return None;
    };
    let Some(ml_row) = checked_align_up(br_f32, H14_SRAM_ALIGN_BYTES) else {
        return None;
    };
    let Some(ml_raw) = bh_g.checked_mul(ml_row) else {
        return None;
    };
    let Some(len_m) = checked_align_up(ml_raw, H14_SRAM_ALIGN_BYTES) else {
        return None;
    };
    let len_l = len_m;

    let Some(bc_f32) = b_c.checked_mul(4) else {
        return None;
    };
    let Some(s_row) = checked_align_up(bc_f32, H14_SRAM_ALIGN_BYTES) else {
        return None;
    };
    let Some(s_raw) = bh_br.checked_mul(s_row) else {
        return None;
    };
    let Some(len_s) = checked_align_up(s_raw, H14_SRAM_ALIGN_BYTES) else {
        return None;
    };

    let off_o_acc = 0usize;
    let off_m = len_o_acc;
    let Some(off_l) = off_m.checked_add(len_m) else {
        return None;
    };
    let Some(off_s) = off_l.checked_add(len_l) else {
        return None;
    };
    let Some(total_bytes) = off_s.checked_add(len_s) else {
        return None;
    };
    Some(FlashAttentionScratchLayout {
        off_o_acc,
        len_o_acc,
        off_m,
        len_m,
        off_l,
        len_l,
        off_s,
        len_s,
        total_bytes,
    })
}

/// Operator 7: Fused tiled FlashAttention-2 (`(Q, K, V) -> O`) with online FP32 softmax (`0x07`).
///
/// Layout: `Q [B, H_q, S_q, d_head]`, `K [B, H_kv, S_kv, d_head]`, `V [B, H_kv, S_kv, d_head]`,
/// `O [B, H_q, S_q, d_head]` (`H_q % H_kv == 0`, supporting MHA, GQA, and MQA).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashAttentionOp {
    pub q: TensorId,
    pub k: TensorId,
    pub v: TensorId,
    pub output: TensorId,
    /// Logit scale (typically `1.0 / sqrt(d_head)`, finite `> 0.0`).
    pub scale: f32,
    pub mask: AttentionMaskKind,
    /// Non-zero iff `SlidingWindow | ChunkCausal`; `0` iff `None | Causal`.
    pub window_or_chunk_size: u16,
    /// Online softmax accumulators (`O_acc`, `m_i`, `l_i`, `S_tile`) held in FP32 (required `true`).
    pub accumulate_fp32: bool,
    /// Optional analytic ALiBi head slope bias (`-m_h * |q_abs - kv_pos|`).
    pub alibi_slopes: bool,
}

/// Group granularity along reduction dimension `K` for [`QuantizedMatMulOp`] (`0x08`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantGroupSize {
    G32 = 0,
    G64 = 1,
    G128 = 2,
    PerChannel = 3,
}

impl QuantGroupSize {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::G32),
            1 => Some(Self::G64),
            2 => Some(Self::G128),
            3 => Some(Self::PerChannel),
            _ => None,
        }
    }

    /// Resolve the group size in elements along `K`.
    #[must_use]
    pub const fn resolve(self, k: usize) -> usize {
        match self {
            Self::G32 => 32,
            Self::G64 => 64,
            Self::G128 => 128,
            Self::PerChannel => k,
        }
    }
}

/// Operator 8: Grouped W4A16 / W4A8 Quantized MatMul / Conv1x1 (`0x08`).
///
/// Packs 4-bit weights (`Int4Sym` or `UInt4Asym`) with explicit group-major FP16 `scale_zero`
/// (`[1, K/G, 1, N]` for symmetric or `[1, K/G, 2, N]` for asymmetric `(scale, neg_zp_scale)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizedMatMulOp {
    pub form: MatMulForm,
    pub input: TensorId,
    pub weight_q4: TensorId,
    pub scale_zero: TensorId,
    pub output: TensorId,
    pub group_size: QuantGroupSize,
    pub transpose_rhs: bool,
    /// Activation scale (`1.0` for W4A16; dequant scale `> 0.0` for W4A8).
    pub act_scale: f32,
    /// Global post-MAC scale multiplier (finite, non-zero).
    pub weight_global_scale: f32,
    /// FP32 MAC accumulation (required `true`).
    pub accumulate_fp32: bool,
}

impl QuantizedMatMulOp {
    /// Validate shapes and extract canonical `{ batch, m, k, n }` GEMM dimensions.
    pub fn extract_dims(&self, graph: &H14Graph) -> Result<MatMulDims, IrError> {
        let inp = graph.require_tensor(self.input)?.shape;
        let wt = graph.require_tensor(self.weight_q4)?.shape;
        let out = graph.require_tensor(self.output)?.shape;

        match self.form {
            MatMulForm::Conv1x1 => {
                let c_in = inp.c;
                let c_out = wt.n;
                if wt.c != c_in || wt.h != 1 || wt.w != 1 {
                    return Err(IrError::ShapeMismatch {
                        context: "QuantizedConv1x1.weight_q4",
                        detail: format!("expected [{c_out}, {c_in}, 1, 1], got {:?}", wt.dims()),
                    });
                }
                let expected_out = TensorShape::nchw(inp.n, c_out, inp.h, inp.w);
                if out != expected_out {
                    return Err(IrError::ShapeMismatch {
                        context: "QuantizedConv1x1.output",
                        detail: format!(
                            "expected {:?}, got {:?}",
                            expected_out.dims(),
                            out.dims()
                        ),
                    });
                }
                let m = inp
                    .h
                    .checked_mul(inp.w)
                    .ok_or(IrError::SizeOverflow("QuantizedConv1x1 spatial M"))?;
                Ok(MatMulDims {
                    batch: inp.n,
                    m,
                    k: c_in,
                    n: c_out,
                })
            }
            MatMulForm::MatMul => {
                let m = inp.h;
                let k = inp.w;
                let (wt_k, n) = if self.transpose_rhs {
                    (wt.w, wt.h)
                } else {
                    (wt.h, wt.w)
                };
                if wt_k != k {
                    return Err(IrError::ShapeMismatch {
                        context: "QuantizedMatMul.weight_q4",
                        detail: format!(
                            "inner dimension K mismatch: input K={k}, weight K={wt_k} (transpose_rhs={})",
                            self.transpose_rhs
                        ),
                    });
                }
                if wt.n != 1 || wt.c != 1 {
                    return Err(IrError::ShapeMismatch {
                        context: "QuantizedMatMul.weight_q4.batch",
                        detail: format!(
                            "quantized weight must be shared 2D [1, 1, ..], got ({}, {})",
                            wt.n, wt.c
                        ),
                    });
                }
                let expected_out = TensorShape::nchw(inp.n, inp.c, m, n);
                if out != expected_out {
                    return Err(IrError::ShapeMismatch {
                        context: "QuantizedMatMul.output",
                        detail: format!(
                            "expected {:?}, got {:?}",
                            expected_out.dims(),
                            out.dims()
                        ),
                    });
                }
                let batch = inp
                    .n
                    .checked_mul(inp.c)
                    .ok_or(IrError::SizeOverflow("QuantizedMatMul batch"))?;
                Ok(MatMulDims { batch, m, k, n })
            }
        }
    }
}

/// Quantize a row-major `[n, k]` FP32 weight matrix into 4-bit integer values (`Int4Sym` or `UInt4Asym`)
/// and group-major FP16 `scale_zero` (`[1, k / group_size, 1 or 2, n]`).
///
/// Returns `(q4_as_f32_ints, scale_zero_f32)` matching [`TensorDesc::const_data_f32`].
pub fn quantize_weight_int4_grouped(
    weights_nk: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
    asymmetric: bool,
) -> Result<(Vec<f32>, Vec<f32>), IrError> {
    if n == 0 || k == 0 || !k.is_multiple_of(2) || group_size == 0 || !k.is_multiple_of(group_size)
    {
        return Err(IrError::InvalidAttribute {
            op: "quantize_weight_int4_grouped",
            detail: format!(
                "invalid dims n={n}, k={k}, group_size={group_size} (require n>0, k>0 even, k % group_size == 0)"
            ),
        });
    }
    let expected = n
        .checked_mul(k)
        .ok_or(IrError::SizeOverflow("quantize_weight_int4_grouped"))?;
    if weights_nk.len() != expected {
        return Err(IrError::ShapeMismatch {
            context: "quantize_weight_int4_grouped",
            detail: format!("expected {expected} weights, got {}", weights_nk.len()),
        });
    }

    let num_groups = k / group_size;
    let sz_planes = if asymmetric { 2 } else { 1 };
    let mut q4 = vec![0.0f32; expected];
    let mut scale_zero = vec![0.0f32; num_groups * sz_planes * n];

    for row in 0..n {
        for g in 0..num_groups {
            let k_start = g * group_size;
            let row_slice = &weights_nk[row * k + k_start..row * k + k_start + group_size];
            if !asymmetric {
                let mut amax = 0.0f32;
                for &w in row_slice {
                    let aw = w.abs();
                    if aw > amax {
                        amax = aw;
                    }
                }
                let s = if amax == 0.0 {
                    1.0f32
                } else {
                    quantize_f32_to_f16((amax / 7.0).max(1e-6))
                };
                scale_zero[g * n + row] = s;
                for (i, &w) in row_slice.iter().enumerate() {
                    let q = if amax == 0.0 {
                        0.0f32
                    } else {
                        (w / s).round().clamp(-8.0, 7.0)
                    };
                    q4[row * k + k_start + i] = q;
                }
            } else {
                let mut w_min = f32::INFINITY;
                let mut w_max = f32::NEG_INFINITY;
                for &w in row_slice {
                    if w < w_min {
                        w_min = w;
                    }
                    if w > w_max {
                        w_max = w;
                    }
                }
                let range = w_max - w_min;
                let (s, neg_zp_s, const_zero) = if range == 0.0 {
                    if w_min == 0.0 {
                        (1.0f32, 0.0f32, true)
                    } else {
                        (
                            quantize_f32_to_f16((w_min.abs() / 15.0).max(1e-6)),
                            quantize_f32_to_f16(w_min),
                            true,
                        )
                    }
                } else {
                    let s = quantize_f32_to_f16((range / 15.0).max(1e-6));
                    let zp = (-w_min / s).round().clamp(0.0, 15.0);
                    let neg_zp_s = quantize_f32_to_f16(-zp * s);
                    (s, neg_zp_s, false)
                };
                let sz_base = g * 2 * n;
                scale_zero[sz_base + row] = s;
                scale_zero[sz_base + n + row] = neg_zp_s;
                for (i, &w) in row_slice.iter().enumerate() {
                    let q = if const_zero {
                        0.0f32
                    } else {
                        ((w - neg_zp_s) / s).round().clamp(0.0, 15.0)
                    };
                    q4[row * k + k_start + i] = q;
                }
            }
        }
    }

    Ok((q4, scale_zero))
}

/// Dequantize grouped 4-bit weights (`[n, k]` row-major) + group-major FP16 `scale_zero`
/// back into `[n, k]` dense floats (optionally quantizing each dequantized weight to FP16
/// to match H14G W4A16 on-the-fly dequantization).
pub fn dequantize_weight_int4_grouped(
    q4_nk: &[f32],
    scale_zero: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
    asymmetric: bool,
    quantize_to_f16: bool,
) -> Result<Vec<f32>, IrError> {
    if n == 0 || k == 0 || !k.is_multiple_of(2) || group_size == 0 || !k.is_multiple_of(group_size)
    {
        return Err(IrError::InvalidAttribute {
            op: "dequantize_weight_int4_grouped",
            detail: format!("invalid dims n={n}, k={k}, group_size={group_size}"),
        });
    }
    let expected = n
        .checked_mul(k)
        .ok_or(IrError::SizeOverflow("dequantize_weight_int4_grouped"))?;
    let num_groups = k / group_size;
    let sz_planes = if asymmetric { 2 } else { 1 };
    let expected_sz = num_groups * sz_planes * n;
    if q4_nk.len() != expected || scale_zero.len() != expected_sz {
        return Err(IrError::ShapeMismatch {
            context: "dequantize_weight_int4_grouped",
            detail: format!(
                "q4 len {} (exp {expected}), scale_zero len {} (exp {expected_sz})",
                q4_nk.len(),
                scale_zero.len()
            ),
        });
    }

    let mut out = vec![0.0f32; expected];
    for row in 0..n {
        for p in 0..k {
            let g = p / group_size;
            let q = if asymmetric {
                q4_nk[row * k + p].round().clamp(0.0, 15.0)
            } else {
                q4_nk[row * k + p].round().clamp(-8.0, 7.0)
            };
            let s_raw = scale_zero[g * sz_planes * n + row];
            let s = if quantize_to_f16 {
                quantize_f32_to_f16(s_raw)
            } else {
                s_raw
            };
            let neg_zp_s = if asymmetric {
                let raw = scale_zero[(g * 2 + 1) * n + row];
                if quantize_to_f16 {
                    quantize_f32_to_f16(raw)
                } else {
                    raw
                }
            } else {
                0.0f32
            };
            let w_hat = q * s + neg_zp_s;
            out[row * k + p] = if quantize_to_f16 {
                quantize_f32_to_f16(w_hat)
            } else {
                w_hat
            };
        }
    }
    Ok(out)
}

/// H14G IR operator enum (StencilANE core ops + Audio-DSP + FlashAttention-2 + W4A16 QuantizedMatMul).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum H14Op {
    MatMulConv1x1(MatMulConv1x1Op),
    LayerNorm(LayerNormOp),
    Activation(ActivationOp),
    Softmax(SoftmaxOp),
    ResidualAdd(ResidualAddOp),
    DepthwiseConv1d(DepthwiseConv1dOp),
    FlashAttention(FlashAttentionOp),
    QuantizedMatMul(QuantizedMatMulOp),
}

impl H14Op {
    /// Return the canonical [`OpOpcode`] byte.
    #[must_use]
    pub const fn opcode(&self) -> OpOpcode {
        match self {
            Self::MatMulConv1x1(_) => OpOpcode::MatMulConv1x1,
            Self::LayerNorm(_) => OpOpcode::LayerNorm,
            Self::Activation(_) => OpOpcode::Activation,
            Self::Softmax(_) => OpOpcode::Softmax,
            Self::ResidualAdd(_) => OpOpcode::ResidualAdd,
            Self::DepthwiseConv1d(_) => OpOpcode::DepthwiseConv1d,
            Self::FlashAttention(_) => OpOpcode::FlashAttention,
            Self::QuantizedMatMul(_) => OpOpcode::QuantizedMatMul,
        }
    }

    /// Return the single SSA output tensor produced by this operator.
    #[must_use]
    pub const fn output(&self) -> TensorId {
        match self {
            Self::MatMulConv1x1(op) => op.output,
            Self::LayerNorm(op) => op.output,
            Self::Activation(op) => op.output,
            Self::Softmax(op) => op.output,
            Self::ResidualAdd(op) => op.output,
            Self::DepthwiseConv1d(op) => op.output,
            Self::FlashAttention(op) => op.output,
            Self::QuantizedMatMul(op) => op.output,
        }
    }

    /// Return all input tensor IDs consumed by this operator (activations + weights/params).
    #[must_use]
    pub fn inputs(&self) -> Vec<TensorId> {
        let mut ids = Vec::with_capacity(3);
        match self {
            Self::MatMulConv1x1(op) => {
                ids.push(op.input);
                ids.push(op.weight);
                if let Some(b) = op.bias {
                    ids.push(b);
                }
            }
            Self::LayerNorm(op) => {
                ids.push(op.input);
                if let Some(g) = op.gamma {
                    ids.push(g);
                }
                if let Some(b) = op.beta {
                    ids.push(b);
                }
            }
            Self::Activation(op) => {
                ids.push(op.input);
            }
            Self::Softmax(op) => {
                ids.push(op.input);
            }
            Self::ResidualAdd(op) => {
                ids.push(op.lhs);
                ids.push(op.rhs);
            }
            Self::DepthwiseConv1d(op) => {
                ids.push(op.input);
                ids.push(op.weight);
                if let Some(b) = op.bias {
                    ids.push(b);
                }
            }
            Self::FlashAttention(op) => {
                ids.push(op.q);
                ids.push(op.k);
                ids.push(op.v);
            }
            Self::QuantizedMatMul(op) => {
                ids.push(op.input);
                ids.push(op.weight_q4);
                ids.push(op.scale_zero);
            }
        }
        ids
    }

    /// Return the primary input tensor eligible for in-place SRAM reuse, if any.
    #[must_use]
    pub const fn inplace_candidate_input(&self) -> Option<TensorId> {
        match self {
            Self::Activation(op) => Some(op.input),
            Self::ResidualAdd(op) if op.allow_inplace_lhs => Some(op.lhs),
            Self::MatMulConv1x1(_)
            | Self::LayerNorm(_)
            | Self::Softmax(_)
            | Self::ResidualAdd(_)
            | Self::DepthwiseConv1d(_)
            | Self::FlashAttention(_)
            | Self::QuantizedMatMul(_) => None,
        }
    }

    /// Estimate total floating-point operations (MAC = 2 FLOPs) for this node.
    pub fn estimated_flops(&self, graph: &H14Graph) -> Result<u64, IrError> {
        match self {
            Self::MatMulConv1x1(op) => {
                let d = op.extract_dims(graph)?;
                let mac_flops = (d.batch as u64)
                    .saturating_mul(d.m as u64)
                    .saturating_mul(d.n as u64)
                    .saturating_mul(d.k as u64)
                    .saturating_mul(2);
                let bias_flops = if op.bias.is_some() {
                    (d.batch as u64)
                        .saturating_mul(d.m as u64)
                        .saturating_mul(d.n as u64)
                } else {
                    0
                };
                Ok(mac_flops.saturating_add(bias_flops))
            }
            Self::LayerNorm(op) => {
                let numel = graph.require_tensor(op.input)?.shape.numel().unwrap_or(0) as u64;
                // mean + var + rsqrt + normalize + affine ~= 8 FLOPs/elem
                Ok(numel.saturating_mul(8))
            }
            Self::Activation(op) => {
                let numel = graph.require_tensor(op.input)?.shape.numel().unwrap_or(0) as u64;
                let per_elem = match op.kind {
                    ActivationKind::GeluExact | ActivationKind::GeluTanh => 10,
                    ActivationKind::Silu => 6,
                    ActivationKind::Relu => 1,
                    ActivationKind::Sigmoid => 5,
                };
                Ok(numel.saturating_mul(per_elem))
            }
            Self::Softmax(op) => {
                let numel = graph.require_tensor(op.input)?.shape.numel().unwrap_or(0) as u64;
                // max + sub + exp + sum + div ~= 6 FLOPs/elem
                Ok(numel.saturating_mul(6))
            }
            Self::ResidualAdd(op) => {
                let numel = graph.require_tensor(op.output)?.shape.numel().unwrap_or(0) as u64;
                Ok(numel.saturating_mul(3))
            }
            Self::DepthwiseConv1d(op) => {
                let out_numel = graph.require_tensor(op.output)?.shape.numel().unwrap_or(0) as u64;
                let mac_flops = out_numel
                    .saturating_mul(op.kernel_size as u64)
                    .saturating_mul(2);
                let bias_flops = if op.bias.is_some() { out_numel } else { 0 };
                Ok(mac_flops.saturating_add(bias_flops))
            }
            Self::FlashAttention(op) => {
                let q_shape = graph.require_tensor(op.q)?.shape;
                let k_shape = graph.require_tensor(op.k)?.shape;
                let b = q_shape.n as u64;
                let h_q = q_shape.c as u64;
                let s_q = q_shape.h as u64;
                let d_head = q_shape.w as u64;
                let s_kv = k_shape.h as u64;
                // 2*d (QK^T) + 2*d (PV) + 8 (online softmax / rescale) per (q, kv) pair.
                let per_pair = d_head.saturating_mul(4).saturating_add(8);
                Ok(b.saturating_mul(h_q)
                    .saturating_mul(s_q)
                    .saturating_mul(s_kv)
                    .saturating_mul(per_pair))
            }
            Self::QuantizedMatMul(op) => {
                let d = op.extract_dims(graph)?;
                let wt = graph.require_tensor(op.weight_q4)?;
                let macs = (d.batch as u64)
                    .saturating_mul(d.m as u64)
                    .saturating_mul(d.n as u64)
                    .saturating_mul(d.k as u64);
                let dequant_per = if wt.dtype == DType::UInt4Asym { 2u64 } else { 1u64 };
                Ok(macs.saturating_mul(2 + dequant_per))
            }
        }
    }

    /// Estimate on-chip temporary SRAM scratchpad bytes needed during execution of this op.
    pub fn scratch_sram_bytes(&self, graph: &H14Graph) -> Result<usize, IrError> {
        let raw = match self {
            Self::MatMulConv1x1(op) => {
                let out = graph.require_tensor(op.output)?;
                if op.accumulate_fp32 && out.dtype != DType::Fp32 {
                    // FP32 accumulator strip for one 16-channel or full output row group.
                    let d = op.extract_dims(graph)?;
                    let strip_m = d.m.min(64);
                    let strip_n = d.n.min(64);
                    strip_m.saturating_mul(strip_n).saturating_mul(4)
                } else {
                    0
                }
            }
            Self::LayerNorm(op) => {
                let inp = graph.require_tensor(op.input)?;
                let outer = inp.shape.numel().unwrap_or(0) / inp.shape.dim(op.axis).max(1);
                // Store per-slice FP32 mean + inv_std (8 B per reduction slice).
                outer.saturating_mul(8)
            }
            Self::Softmax(op) => {
                let inp = graph.require_tensor(op.input)?;
                let outer = inp.shape.numel().unwrap_or(0) / inp.shape.dim(op.axis).max(1);
                // Store per-slice FP32 max + sum_exp (8 B per reduction slice).
                outer.saturating_mul(8)
            }
            Self::DepthwiseConv1d(op) => {
                let out = graph.require_tensor(op.output)?;
                if op.accumulate_fp32 && out.dtype != DType::Fp32 {
                    let strip_c = out.shape.c.min(64);
                    let strip_w = out.shape.w.min(64);
                    strip_c.saturating_mul(strip_w).saturating_mul(4)
                } else {
                    0
                }
            }
            Self::FlashAttention(op) => {
                let q = graph.require_tensor(op.q)?.shape;
                let k = graph.require_tensor(op.k)?.shape;
                let bh = q
                    .n
                    .checked_mul(q.c)
                    .ok_or(IrError::SizeOverflow("FlashAttention scratch bh"))?;
                let layout = flash_attention_scratch_layout(bh, q.h, k.h, q.w)
                    .ok_or(IrError::SizeOverflow("FlashAttention scratch layout"))?;
                layout.total_bytes
            }
            Self::QuantizedMatMul(op) => {
                let out = graph.require_tensor(op.output)?;
                if op.accumulate_fp32 && out.dtype != DType::Fp32 {
                    let d = op.extract_dims(graph)?;
                    let strip_m = d.m.min(64);
                    let strip_n = d.n.min(64);
                    strip_m.saturating_mul(strip_n).saturating_mul(4)
                } else {
                    0
                }
            }
            Self::Activation(_) | Self::ResidualAdd(_) => 0,
        };
        if raw == 0 {
            Ok(0)
        } else {
            Ok(align_up(raw, H14_SRAM_ALIGN_BYTES))
        }
    }
}

impl MatMulConv1x1Op {
    /// Validate and extract canonical `{ batch, m, k, n }` dimensions from `graph`.
    pub fn extract_dims(&self, graph: &H14Graph) -> Result<MatMulDims, IrError> {
        let inp = graph.require_tensor(self.input)?.shape;
        let wt = graph.require_tensor(self.weight)?.shape;
        let out = graph.require_tensor(self.output)?.shape;

        match self.form {
            MatMulForm::Conv1x1 => {
                let c_in = inp.c;
                let c_out = wt.n;
                if wt.c != c_in || wt.h != 1 || wt.w != 1 {
                    return Err(IrError::ShapeMismatch {
                        context: "Conv1x1.weight",
                        detail: format!(
                            "expected [{c_out}, {c_in}, 1, 1], got {:?}",
                            wt.dims()
                        ),
                    });
                }
                let expected_out = TensorShape::nchw(inp.n, c_out, inp.h, inp.w);
                if out != expected_out {
                    return Err(IrError::ShapeMismatch {
                        context: "Conv1x1.output",
                        detail: format!(
                            "expected {:?}, got {:?}",
                            expected_out.dims(),
                            out.dims()
                        ),
                    });
                }
                let m = inp
                    .h
                    .checked_mul(inp.w)
                    .ok_or(IrError::SizeOverflow("Conv1x1 spatial M"))?;
                Ok(MatMulDims {
                    batch: inp.n,
                    m,
                    k: c_in,
                    n: c_out,
                })
            }
            MatMulForm::MatMul => {
                let m = inp.h;
                let k = inp.w;
                let (wt_k, n) = if self.transpose_rhs {
                    (wt.w, wt.h)
                } else {
                    (wt.h, wt.w)
                };
                if wt_k != k {
                    return Err(IrError::ShapeMismatch {
                        context: "MatMul.weight",
                        detail: format!(
                            "inner dimension K mismatch: input K={k}, weight K={wt_k} (transpose_rhs={})",
                            self.transpose_rhs
                        ),
                    });
                }
                if (wt.n != 1 && wt.n != inp.n) || (wt.c != 1 && wt.c != inp.c) {
                    return Err(IrError::ShapeMismatch {
                        context: "MatMul.weight.batch",
                        detail: format!(
                            "weight batch/head ({}, {}) incompatible with input ({}, {})",
                            wt.n, wt.c, inp.n, inp.c
                        ),
                    });
                }
                let expected_out = TensorShape::nchw(inp.n, inp.c, m, n);
                if out != expected_out {
                    return Err(IrError::ShapeMismatch {
                        context: "MatMul.output",
                        detail: format!(
                            "expected {:?}, got {:?}",
                            expected_out.dims(),
                            out.dims()
                        ),
                    });
                }
                let batch = inp
                    .n
                    .checked_mul(inp.c)
                    .ok_or(IrError::SizeOverflow("MatMul batch"))?;
                Ok(MatMulDims { batch, m, k, n })
            }
        }
    }
}

// ============================================================================
// Tensor Descriptor, Node, Graph, Validation & Builder
// ============================================================================

/// Complete descriptor for a single SSA tensor in an [`H14Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct TensorDesc {
    pub id: TensorId,
    pub name: String,
    pub shape: TensorShape,
    pub dtype: DType,
    pub role: MemoryRole,
    pub memory_space: MemorySpace,
    /// Optional embedded constant tensor values (row-major NCHW `f32`, length == `shape.numel()`).
    pub const_data_f32: Option<Vec<f32>>,
}

impl TensorDesc {
    /// Checked H14G SRAM footprint (`64 B` row-padded).
    #[must_use]
    pub const fn sram_bytes(&self) -> Option<usize> {
        self.shape.ane_padded_bytes(self.dtype)
    }

    /// Checked `16 KiB` host BO allocation size.
    #[must_use]
    pub const fn host_bo_bytes(&self) -> Option<usize> {
        self.shape.host_bo_bytes(self.dtype)
    }
}

/// One topological SSA operator node inside an [`H14Graph`].
#[derive(Debug, Clone, PartialEq)]
pub struct H14Node {
    pub id: NodeId,
    pub name: String,
    pub op: H14Op,
}

/// Validation & runtime errors for [`H14Graph`], [`H14GraphBuilder`], and evaluators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrError {
    EmptyGraph,
    DuplicateTensorId(TensorId),
    DuplicateNodeId(NodeId),
    UnknownTensor(TensorId),
    ShapeMismatch {
        context: &'static str,
        detail: String,
    },
    InvalidShape {
        tensor: String,
        dims: [usize; 4],
    },
    InvalidAttribute {
        op: &'static str,
        detail: String,
    },
    SsaViolation {
        tensor: TensorId,
        detail: String,
    },
    ForbiddenAgxGpuVram {
        tensor: TensorId,
        name: String,
    },
    TooManyIoBindings {
        count: usize,
        max: usize,
    },
    MissingInputData(TensorId),
    SizeOverflow(&'static str),
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(f, "H14Graph contains no operator nodes"),
            Self::DuplicateTensorId(id) => write!(f, "duplicate TensorId({})", id.0),
            Self::DuplicateNodeId(id) => write!(f, "duplicate NodeId({})", id.0),
            Self::UnknownTensor(id) => write!(f, "unknown TensorId({})", id.0),
            Self::ShapeMismatch { context, detail } => {
                write!(f, "shape mismatch in {context}: {detail}")
            }
            Self::InvalidShape { tensor, dims } => {
                write!(f, "invalid zero-sized shape {dims:?} for tensor `{tensor}`")
            }
            Self::InvalidAttribute { op, detail } => {
                write!(f, "invalid attribute on `{op}`: {detail}")
            }
            Self::SsaViolation { tensor, detail } => {
                write!(f, "SSA violation on TensorId({}): {detail}", tensor.0)
            }
            Self::ForbiddenAgxGpuVram { tensor, name } => write!(
                f,
                "tensor `{name}` (TensorId({})) requested forbidden AgxGpuVram (0 B VRAM invariant)",
                tensor.0
            ),
            Self::TooManyIoBindings { count, max } => {
                write!(f, "graph IO binding count {count} exceeds DRM_ANE_MAX_BINDS ({max})")
            }
            Self::MissingInputData(id) => write!(f, "missing runtime input data for TensorId({})", id.0),
            Self::SizeOverflow(ctx) => write!(f, "byte/dimension size overflow in {ctx}"),
        }
    }
}

impl std::error::Error for IrError {}

/// High-level summary produced by [`H14Graph::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphSummary {
    pub tensor_count: usize,
    pub node_count: usize,
    pub input_count: usize,
    pub output_count: usize,
    pub total_flops: u64,
    pub distinct_opcodes: Vec<OpOpcode>,
    pub covers_all_five_stencil_ops: bool,
    pub agx_gpu_vram_bytes: usize,
}

/// Validated SSA computation graph targeting Apple H14G ANE.
#[derive(Debug, Clone, PartialEq)]
pub struct H14Graph {
    pub name: String,
    pub tensors: Vec<TensorDesc>,
    pub nodes: Vec<H14Node>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
}

impl H14Graph {
    /// Look up a tensor descriptor by [`TensorId`].
    #[must_use]
    pub fn tensor(&self, id: TensorId) -> Option<&TensorDesc> {
        self.tensors.iter().find(|t| t.id == id)
    }

    /// Look up a tensor descriptor, returning [`IrError::UnknownTensor`] if absent.
    pub fn require_tensor(&self, id: TensorId) -> Result<&TensorDesc, IrError> {
        self.tensor(id).ok_or(IrError::UnknownTensor(id))
    }

    /// Look up an operator node by [`NodeId`].
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&H14Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Return deduplicated sorted list of [`OpOpcode`]s present in this graph.
    #[must_use]
    pub fn used_opcodes(&self) -> Vec<OpOpcode> {
        let mut ops: Vec<OpOpcode> = self.nodes.iter().map(|n| n.op.opcode()).collect();
        ops.sort_unstable();
        ops.dedup();
        ops
    }

    /// Returns `true` iff the graph exercises all 5 Week-4 StencilANE kill-gate opcodes.
    #[must_use]
    pub fn covers_all_five_stencil_ops(&self) -> bool {
        let used = self.used_opcodes();
        STENCIL_ANE_KILL_GATE_OPCODES
            .iter()
            .all(|op| used.binary_search(op).is_ok())
    }

    /// Estimate total graph FLOPs across all nodes.
    pub fn total_estimated_flops(&self) -> Result<u64, IrError> {
        let mut total = 0u64;
        for node in &self.nodes {
            total = total.saturating_add(node.op.estimated_flops(self)?);
        }
        Ok(total)
    }

    /// Validate all structural, SSA, shape, attribute, ABI, and 0 B AGX VRAM invariants.
    pub fn validate(&self) -> Result<GraphSummary, IrError> {
        if self.nodes.is_empty() {
            return Err(IrError::EmptyGraph);
        }

        // 1. Validate tensors: uniqueness, positive shapes, non-overflowing sizes, 0 B AGX VRAM.
        let mut seen_tensors = BTreeMap::new();
        for t in &self.tensors {
            if seen_tensors.insert(t.id, t).is_some() {
                return Err(IrError::DuplicateTensorId(t.id));
            }
            if t.memory_space == MemorySpace::AgxGpuVram {
                return Err(IrError::ForbiddenAgxGpuVram {
                    tensor: t.id,
                    name: t.name.clone(),
                });
            }
            if !t.shape.is_valid() {
                return Err(IrError::InvalidShape {
                    tensor: t.name.clone(),
                    dims: t.shape.dims(),
                });
            }
            let numel = t
                .shape
                .numel()
                .ok_or(IrError::SizeOverflow("tensor.shape.numel"))?;
            let _ = t
                .shape
                .host_bo_bytes(t.dtype)
                .ok_or(IrError::SizeOverflow("tensor.host_bo_bytes"))?;
            if let Some(ref data) = t.const_data_f32
                && data.len() != numel
            {
                return Err(IrError::ShapeMismatch {
                    context: "TensorDesc.const_data_f32",
                    detail: format!(
                        "tensor `{}` expects {numel} elements, got {}",
                        t.name,
                        data.len()
                    ),
                });
            }
        }

        // 2. Validate graph inputs & outputs exist and satisfy DRM_ANE_MAX_BINDS.
        let mut defined_before_step: BTreeMap<TensorId, usize> = BTreeMap::new();
        for &inp in &self.inputs {
            if !seen_tensors.contains_key(&inp) {
                return Err(IrError::UnknownTensor(inp));
            }
            defined_before_step.insert(inp, 0);
        }
        for t in &self.tensors {
            if t.role == MemoryRole::Weight {
                defined_before_step.insert(t.id, 0);
            }
        }
        if self.outputs.is_empty() {
            return Err(IrError::InvalidAttribute {
                op: "H14Graph",
                detail: "graph must declare at least one output tensor".to_string(),
            });
        }
        for &out in &self.outputs {
            if !seen_tensors.contains_key(&out) {
                return Err(IrError::UnknownTensor(out));
            }
        }

        let external_io_count = self.inputs.len().saturating_add(self.outputs.len());
        if external_io_count > DRM_ANE_MAX_BINDS as usize {
            return Err(IrError::TooManyIoBindings {
                count: external_io_count,
                max: DRM_ANE_MAX_BINDS as usize,
            });
        }

        // 3. Validate nodes in topological SSA order + per-op shape/attribute rules.
        let mut seen_nodes = BTreeMap::new();
        let mut total_flops = 0u64;

        for (step, node) in self.nodes.iter().enumerate() {
            if seen_nodes.insert(node.id, step).is_some() {
                return Err(IrError::DuplicateNodeId(node.id));
            }
            for input_id in node.op.inputs() {
                if !seen_tensors.contains_key(&input_id) {
                    return Err(IrError::UnknownTensor(input_id));
                }
                if !defined_before_step.contains_key(&input_id) {
                    return Err(IrError::SsaViolation {
                        tensor: input_id,
                        detail: format!(
                            "consumed by node `{}` (step {step}) before definition",
                            node.name
                        ),
                    });
                }
            }
            let out_id = node.op.output();
            if !seen_tensors.contains_key(&out_id) {
                return Err(IrError::UnknownTensor(out_id));
            }
            if let Some(prev) = defined_before_step.insert(out_id, step + 1) {
                return Err(IrError::SsaViolation {
                    tensor: out_id,
                    detail: format!(
                        "multiple definitions (previous step {prev}, redefined at node `{}`)",
                        node.name
                    ),
                });
            }

            self.validate_op(&node.op)?;
            total_flops = total_flops.saturating_add(node.op.estimated_flops(self)?);
        }

        for &out in &self.outputs {
            if !defined_before_step.contains_key(&out) {
                return Err(IrError::SsaViolation {
                    tensor: out,
                    detail: "graph output is never produced by any input or operator".to_string(),
                });
            }
        }

        let distinct_opcodes = self.used_opcodes();
        let covers_all = self.covers_all_five_stencil_ops();

        Ok(GraphSummary {
            tensor_count: self.tensors.len(),
            node_count: self.nodes.len(),
            input_count: self.inputs.len(),
            output_count: self.outputs.len(),
            total_flops,
            distinct_opcodes,
            covers_all_five_stencil_ops: covers_all,
            agx_gpu_vram_bytes: 0,
        })
    }

    fn validate_op(&self, op: &H14Op) -> Result<(), IrError> {
        match op {
            H14Op::MatMulConv1x1(m) => {
                if !m.weight_scale.is_finite() || m.weight_scale == 0.0 {
                    return Err(IrError::InvalidAttribute {
                        op: "MatMulConv1x1",
                        detail: format!("weight_scale must be finite non-zero, got {}", m.weight_scale),
                    });
                }
                let dims = m.extract_dims(self)?;
                if let Some(bias_id) = m.bias {
                    let b = self.require_tensor(bias_id)?;
                    let b_numel = b.shape.numel().unwrap_or(0);
                    if b_numel != dims.n {
                        return Err(IrError::ShapeMismatch {
                            context: "MatMulConv1x1.bias",
                            detail: format!("expected {} bias elements, got {}", dims.n, b_numel),
                        });
                    }
                }
                Ok(())
            }
            H14Op::LayerNorm(ln) => {
                if !ln.eps.is_finite() || ln.eps <= 0.0 {
                    return Err(IrError::InvalidAttribute {
                        op: "LayerNorm",
                        detail: format!("eps must be finite > 0, got {}", ln.eps),
                    });
                }
                let inp = self.require_tensor(ln.input)?;
                let out = self.require_tensor(ln.output)?;
                if inp.shape != out.shape {
                    return Err(IrError::ShapeMismatch {
                        context: "LayerNorm.output",
                        detail: format!(
                            "output shape {:?} must equal input {:?}",
                            out.shape.dims(),
                            inp.shape.dims()
                        ),
                    });
                }
                let norm_dim = inp.shape.dim(ln.axis);
                if let Some(g_id) = ln.gamma {
                    let g = self.require_tensor(g_id)?;
                    if g.shape.numel() != Some(norm_dim) {
                        return Err(IrError::ShapeMismatch {
                            context: "LayerNorm.gamma",
                            detail: format!("expected {norm_dim} elems, got {:?}", g.shape.dims()),
                        });
                    }
                }
                if let Some(b_id) = ln.beta {
                    let b = self.require_tensor(b_id)?;
                    if b.shape.numel() != Some(norm_dim) {
                        return Err(IrError::ShapeMismatch {
                            context: "LayerNorm.beta",
                            detail: format!("expected {norm_dim} elems, got {:?}", b.shape.dims()),
                        });
                    }
                }
                Ok(())
            }
            H14Op::Activation(act) => {
                let inp = self.require_tensor(act.input)?;
                let out = self.require_tensor(act.output)?;
                if inp.shape != out.shape {
                    return Err(IrError::ShapeMismatch {
                        context: "Activation.output",
                        detail: format!(
                            "output shape {:?} must equal input {:?}",
                            out.shape.dims(),
                            inp.shape.dims()
                        ),
                    });
                }
                Ok(())
            }
            H14Op::Softmax(sm) => {
                if !sm.scale.is_finite() || sm.scale <= 0.0 {
                    return Err(IrError::InvalidAttribute {
                        op: "Softmax",
                        detail: format!("scale must be finite > 0, got {}", sm.scale),
                    });
                }
                let inp = self.require_tensor(sm.input)?;
                let out = self.require_tensor(sm.output)?;
                if inp.shape != out.shape {
                    return Err(IrError::ShapeMismatch {
                        context: "Softmax.output",
                        detail: format!(
                            "output shape {:?} must equal input {:?}",
                            out.shape.dims(),
                            inp.shape.dims()
                        ),
                    });
                }
                if sm.causal_mask && sm.axis != TensorAxis::W {
                    return Err(IrError::InvalidAttribute {
                        op: "Softmax",
                        detail: "causal_mask requires axis == TensorAxis::W".to_string(),
                    });
                }
                Ok(())
            }
            H14Op::ResidualAdd(add) => {
                if !add.alpha.is_finite() || !add.beta.is_finite() {
                    return Err(IrError::InvalidAttribute {
                        op: "ResidualAdd",
                        detail: "alpha and beta must be finite".to_string(),
                    });
                }
                let lhs = self.require_tensor(add.lhs)?;
                let rhs = self.require_tensor(add.rhs)?;
                let out = self.require_tensor(add.output)?;
                if lhs.shape != out.shape {
                    return Err(IrError::ShapeMismatch {
                        context: "ResidualAdd.output",
                        detail: format!(
                            "output shape {:?} must equal lhs {:?}",
                            out.shape.dims(),
                            lhs.shape.dims()
                        ),
                    });
                }
                if !shapes_broadcast_compatible(lhs.shape, rhs.shape) {
                    return Err(IrError::ShapeMismatch {
                        context: "ResidualAdd.rhs",
                        detail: format!(
                            "rhs {:?} is not broadcast-compatible into lhs {:?}",
                            rhs.shape.dims(),
                            lhs.shape.dims()
                        ),
                    });
                }
                Ok(())
            }
            H14Op::DepthwiseConv1d(dw) => {
                if dw.kernel_size == 0 || dw.stride == 0 || dw.dilation == 0 {
                    return Err(IrError::InvalidAttribute {
                        op: "DepthwiseConv1d",
                        detail: format!(
                            "kernel_size={}, stride={}, dilation={} must all be >= 1",
                            dw.kernel_size, dw.stride, dw.dilation
                        ),
                    });
                }
                if dw.stride > u16::MAX as usize || dw.padding > u16::MAX as usize {
                    return Err(IrError::InvalidAttribute {
                        op: "DepthwiseConv1d",
                        detail: format!(
                            "stride={} or padding={} exceeds u16 wire range",
                            dw.stride, dw.padding
                        ),
                    });
                }
                if u32::try_from(dw.kernel_size).is_err() || u32::try_from(dw.dilation).is_err() {
                    return Err(IrError::InvalidAttribute {
                        op: "DepthwiseConv1d",
                        detail: format!(
                            "kernel_size={} or dilation={} exceeds u32 wire range",
                            dw.kernel_size, dw.dilation
                        ),
                    });
                }
                let inp = self.require_tensor(dw.input)?;
                let wt = self.require_tensor(dw.weight)?;
                let out = self.require_tensor(dw.output)?;

                let expected_wt = TensorShape::nchw(inp.shape.c, 1, 1, dw.kernel_size);
                if wt.shape != expected_wt {
                    return Err(IrError::ShapeMismatch {
                        context: "DepthwiseConv1d.weight",
                        detail: format!(
                            "expected {:?}, got {:?}",
                            expected_wt.dims(),
                            wt.shape.dims()
                        ),
                    });
                }
                let Some(w_out) = depthwise_conv1d_out_len(
                    inp.shape.w,
                    dw.kernel_size,
                    dw.stride,
                    dw.padding,
                    dw.dilation,
                    dw.causal,
                ) else {
                    return Err(IrError::InvalidAttribute {
                        op: "DepthwiseConv1d",
                        detail: format!(
                            "invalid output width for w_in={}, k={}, stride={}, pad={}, dilation={}, causal={}",
                            inp.shape.w, dw.kernel_size, dw.stride, dw.padding, dw.dilation, dw.causal
                        ),
                    });
                };
                let expected_out = TensorShape::nchw(inp.shape.n, inp.shape.c, inp.shape.h, w_out);
                if out.shape != expected_out {
                    return Err(IrError::ShapeMismatch {
                        context: "DepthwiseConv1d.output",
                        detail: format!(
                            "expected {:?}, got {:?}",
                            expected_out.dims(),
                            out.shape.dims()
                        ),
                    });
                }
                if let Some(bias_id) = dw.bias {
                    let b = self.require_tensor(bias_id)?;
                    let b_numel = b.shape.numel().unwrap_or(0);
                    if b_numel != inp.shape.c {
                        return Err(IrError::ShapeMismatch {
                            context: "DepthwiseConv1d.bias",
                            detail: format!("expected {} bias elements, got {}", inp.shape.c, b_numel),
                        });
                    }
                }
                Ok(())
            }
            H14Op::FlashAttention(fa) => {
                if !fa.scale.is_finite() || fa.scale <= 0.0 {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!("scale must be finite > 0, got {}", fa.scale),
                    });
                }
                if !fa.accumulate_fp32 {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: "accumulate_fp32 must be true for numerically stable online softmax"
                            .to_string(),
                    });
                }
                let needs_win = matches!(
                    fa.mask,
                    AttentionMaskKind::SlidingWindow | AttentionMaskKind::ChunkCausal
                );
                if needs_win != (fa.window_or_chunk_size > 0) {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!(
                            "window_or_chunk_size={} inconsistent with mask {:?}",
                            fa.window_or_chunk_size, fa.mask
                        ),
                    });
                }

                let q = self.require_tensor(fa.q)?;
                let k = self.require_tensor(fa.k)?;
                let v = self.require_tensor(fa.v)?;
                let out = self.require_tensor(fa.output)?;

                let (b, h_q, s_q, d_head) = (q.shape.n, q.shape.c, q.shape.h, q.shape.w);
                let (kb, h_kv, s_kv, kd) = (k.shape.n, k.shape.c, k.shape.h, k.shape.w);
                if kb != b || kd != d_head {
                    return Err(IrError::ShapeMismatch {
                        context: "FlashAttention.k",
                        detail: format!(
                            "K shape {:?} incompatible with Q shape {:?}",
                            k.shape.dims(),
                            q.shape.dims()
                        ),
                    });
                }
                if v.shape != k.shape {
                    return Err(IrError::ShapeMismatch {
                        context: "FlashAttention.v",
                        detail: format!(
                            "V shape {:?} must equal K shape {:?}",
                            v.shape.dims(),
                            k.shape.dims()
                        ),
                    });
                }
                if out.shape != q.shape {
                    return Err(IrError::ShapeMismatch {
                        context: "FlashAttention.output",
                        detail: format!(
                            "O shape {:?} must equal Q shape {:?}",
                            out.shape.dims(),
                            q.shape.dims()
                        ),
                    });
                }
                if h_kv == 0 || h_q < h_kv || !h_q.is_multiple_of(h_kv) || h_kv > u16::MAX as usize
                {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!(
                            "invalid head counts H_q={h_q}, H_kv={h_kv} (require H_q % H_kv == 0 and H_kv <= u16::MAX)"
                        ),
                    });
                }
                if d_head == 0 || d_head > 256 || !d_head.is_multiple_of(H14_CHANNEL_TILE_MIN) {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!(
                            "d_head={d_head} must be a multiple of {H14_CHANNEL_TILE_MIN} in 16..=256"
                        ),
                    });
                }
                if matches!(
                    fa.mask,
                    AttentionMaskKind::Causal | AttentionMaskKind::SlidingWindow
                ) && s_q > s_kv
                {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!(
                            "{:?} mask requires S_q ({s_q}) <= S_kv ({s_kv})",
                            fa.mask
                        ),
                    });
                }
                if !matches!(q.dtype, DType::Fp16 | DType::Fp32) {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!("Q dtype {:?} must be Fp16 or Fp32", q.dtype),
                    });
                }
                if k.dtype != v.dtype {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!(
                            "K dtype {:?} must equal V dtype {:?}",
                            k.dtype, v.dtype
                        ),
                    });
                }
                let kv_dtype_ok = match q.dtype {
                    DType::Fp16 => matches!(k.dtype, DType::Fp16 | DType::Int8),
                    DType::Fp32 => k.dtype == DType::Fp32,
                    _ => false,
                };
                if !kv_dtype_ok {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!(
                            "K/V dtype {:?} incompatible with Q dtype {:?}",
                            k.dtype, q.dtype
                        ),
                    });
                }
                if !matches!(out.dtype, DType::Fp16 | DType::Fp32) {
                    return Err(IrError::InvalidAttribute {
                        op: "FlashAttention",
                        detail: format!("O dtype {:?} must be Fp16 or Fp32", out.dtype),
                    });
                }
                Ok(())
            }
            H14Op::QuantizedMatMul(qm) => {
                if !qm.accumulate_fp32 {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: "accumulate_fp32 must be true for W4A16/W4A8".to_string(),
                    });
                }
                if !qm.act_scale.is_finite() || qm.act_scale <= 0.0 {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!("act_scale must be finite > 0, got {}", qm.act_scale),
                    });
                }
                if !qm.weight_global_scale.is_finite() || qm.weight_global_scale == 0.0 {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!(
                            "weight_global_scale must be finite non-zero, got {}",
                            qm.weight_global_scale
                        ),
                    });
                }
                let inp = self.require_tensor(qm.input)?;
                let wt = self.require_tensor(qm.weight_q4)?;
                let sz = self.require_tensor(qm.scale_zero)?;
                let out = self.require_tensor(qm.output)?;

                if !matches!(inp.dtype, DType::Fp16 | DType::Int8) {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!("input dtype {:?} must be Fp16 or Int8", inp.dtype),
                    });
                }
                if !wt.dtype.is_quantized_int4() {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!(
                            "weight_q4 dtype {:?} must be Int4Sym or UInt4Asym",
                            wt.dtype
                        ),
                    });
                }
                if sz.dtype != DType::Fp16 {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!("scale_zero dtype {:?} must be Fp16", sz.dtype),
                    });
                }
                if !matches!(out.dtype, DType::Fp16 | DType::Fp32) {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!("output dtype {:?} must be Fp16 or Fp32", out.dtype),
                    });
                }
                let dims = qm.extract_dims(self)?;
                let g = qm.group_size.resolve(dims.k);
                if !dims.k.is_multiple_of(2) || g == 0 || !dims.k.is_multiple_of(g) {
                    return Err(IrError::InvalidAttribute {
                        op: "QuantizedMatMul",
                        detail: format!(
                            "K={} must be even and divisible by group_size={g}",
                            dims.k
                        ),
                    });
                }
                let sz_planes = if wt.dtype == DType::UInt4Asym { 2 } else { 1 };
                let expected_sz = TensorShape::nchw(1, dims.k / g, sz_planes, dims.n);
                if sz.shape != expected_sz {
                    return Err(IrError::ShapeMismatch {
                        context: "QuantizedMatMul.scale_zero",
                        detail: format!(
                            "expected group-major {:?}, got {:?}",
                            expected_sz.dims(),
                            sz.shape.dims()
                        ),
                    });
                }
                Ok(())
            }
        }
    }
}

/// Returns `true` iff `src` can broadcast elementwise into `dst` (each dim equals `dst` or `1`).
#[must_use]
pub const fn shapes_broadcast_compatible(dst: TensorShape, src: TensorShape) -> bool {
    (src.n == dst.n || src.n == 1)
        && (src.c == dst.c || src.c == 1)
        && (src.h == dst.h || src.h == 1)
        && (src.w == dst.w || src.w == 1)
}

/// Fluent SSA graph builder for constructing validated 5-op StencilANE graphs.
#[derive(Debug, Clone)]
pub struct H14GraphBuilder {
    name: String,
    tensors: Vec<TensorDesc>,
    nodes: Vec<H14Node>,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
}

impl H14GraphBuilder {
    /// Start a new empty [`H14GraphBuilder`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    fn next_tensor_id(&self) -> TensorId {
        TensorId(self.tensors.len() as u32)
    }

    fn next_node_id(&self) -> NodeId {
        NodeId(self.nodes.len() as u32)
    }

    fn get_tensor(&self, id: TensorId) -> Result<&TensorDesc, IrError> {
        self.tensors
            .get(id.0 as usize)
            .ok_or(IrError::UnknownTensor(id))
    }

    fn push_tensor(
        &mut self,
        name: impl Into<String>,
        shape: TensorShape,
        dtype: DType,
        role: MemoryRole,
        memory_space: MemorySpace,
        const_data_f32: Option<Vec<f32>>,
    ) -> Result<TensorId, IrError> {
        let name = name.into();
        if !shape.is_valid() {
            return Err(IrError::InvalidShape {
                tensor: name,
                dims: shape.dims(),
            });
        }
        let numel = shape.numel().ok_or(IrError::SizeOverflow("tensor numel"))?;
        if let Some(ref data) = const_data_f32
            && data.len() != numel
        {
            return Err(IrError::ShapeMismatch {
                context: "const_data_f32",
                detail: format!("tensor `{name}` expects {numel} elems, got {}", data.len()),
            });
        }
        let id = self.next_tensor_id();
        self.tensors.push(TensorDesc {
            id,
            name,
            shape,
            dtype,
            role,
            memory_space,
            const_data_f32,
        });
        Ok(id)
    }

    /// Declare an external graph activation input residing in `AneHostBo` (0 B AGX VRAM).
    pub fn input(
        &mut self,
        name: impl Into<String>,
        shape: TensorShape,
        dtype: DType,
    ) -> Result<TensorId, IrError> {
        let id = self.push_tensor(
            name,
            shape,
            dtype,
            MemoryRole::GraphInput,
            MemorySpace::AneHostBo,
            None,
        )?;
        self.inputs.push(id);
        Ok(id)
    }

    /// Declare a static weight / parameter tensor residing in `AneHostBo` (0 B AGX VRAM).
    pub fn weight(
        &mut self,
        name: impl Into<String>,
        shape: TensorShape,
        dtype: DType,
        const_data_f32: Option<Vec<f32>>,
    ) -> Result<TensorId, IrError> {
        self.push_tensor(
            name,
            shape,
            dtype,
            MemoryRole::Weight,
            MemorySpace::AneHostBo,
            const_data_f32,
        )
    }

    /// Append a native ANE `Conv1x1` node (`[B, C_in, H, W] * [C_out, C_in, 1, 1] -> [B, C_out, H, W]`).
    pub fn conv1x1(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        weight: TensorId,
        bias: Option<TensorId>,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let wt_shape = self.get_tensor(weight)?.shape;
        let out_shape = TensorShape::nchw(inp_shape.n, wt_shape.n, inp_shape.h, inp_shape.w);
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            out_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::MatMulConv1x1(MatMulConv1x1Op {
                form: MatMulForm::Conv1x1,
                input,
                weight,
                bias,
                output: out_id,
                transpose_rhs: false,
                weight_scale: 1.0,
                accumulate_fp32: true,
            }),
        });
        Ok(out_id)
    }

    /// Append a batched 2D `MatMul` node (`[B, H, M, K] * [B|1, H|1, K, N] -> [B, H, M, N]`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        weight: TensorId,
        bias: Option<TensorId>,
        transpose_rhs: bool,
        weight_scale: f32,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let wt_shape = self.get_tensor(weight)?.shape;
        let out_n = if transpose_rhs { wt_shape.h } else { wt_shape.w };
        let out_shape = TensorShape::nchw(inp_shape.n, inp_shape.c, inp_shape.h, out_n);
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            out_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::MatMulConv1x1(MatMulConv1x1Op {
                form: MatMulForm::MatMul,
                input,
                weight,
                bias,
                output: out_id,
                transpose_rhs,
                weight_scale,
                accumulate_fp32: true,
            }),
        });
        Ok(out_id)
    }

    /// Append a `LayerNorm` node along `axis`.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        gamma: Option<TensorId>,
        beta: Option<TensorId>,
        axis: TensorAxis,
        eps: f32,
        rms_norm: bool,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            inp_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::LayerNorm(LayerNormOp {
                input,
                gamma,
                beta,
                output: out_id,
                axis,
                eps,
                rms_norm,
            }),
        });
        Ok(out_id)
    }

    /// Append an elementwise `GELU` or `SiLU` activation node.
    pub fn activation(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        kind: ActivationKind,
        approx: ActivationApprox,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            inp_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::Activation(ActivationOp {
                kind,
                approx,
                input,
                output: out_id,
            }),
        });
        Ok(out_id)
    }

    /// Convenience helper for `GELU` (`GeluExact` or `GeluTanh`).
    pub fn gelu(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        tanh_variant: bool,
        approx: ActivationApprox,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let kind = if tanh_variant {
            ActivationKind::GeluTanh
        } else {
            ActivationKind::GeluExact
        };
        self.activation(name, input, kind, approx, out_dtype)
    }

    /// Convenience helper for `SiLU` (Swish).
    pub fn silu(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        approx: ActivationApprox,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        self.activation(name, input, ActivationKind::Silu, approx, out_dtype)
    }

    /// Convenience helper for `ReLU` (`max(0.0, x)`).
    pub fn relu(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        self.activation(name, input, ActivationKind::Relu, ActivationApprox::ExactFp32, out_dtype)
    }

    /// Convenience helper for `Sigmoid` (`1 / (1 + exp(-x))`).
    pub fn sigmoid(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        approx: ActivationApprox,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        self.activation(name, input, ActivationKind::Sigmoid, approx, out_dtype)
    }

    /// Append a per-channel `DepthwiseConv1d` node along `W`.
    ///
    /// Expects `weight` with shape `[C, 1, 1, kernel_size]` and optional `bias` with `C` elements.
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv1d(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        weight: TensorId,
        bias: Option<TensorId>,
        stride: usize,
        padding: usize,
        dilation: usize,
        causal: bool,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let wt_shape = self.get_tensor(weight)?.shape;
        let kernel_size = wt_shape.w;
        let Some(w_out) =
            depthwise_conv1d_out_len(inp_shape.w, kernel_size, stride, padding, dilation, causal)
        else {
            return Err(IrError::InvalidAttribute {
                op: "DepthwiseConv1d",
                detail: format!(
                    "cannot compute output width for w_in={}, k={}, stride={}, pad={}, dilation={}, causal={}",
                    inp_shape.w, kernel_size, stride, padding, dilation, causal
                ),
            });
        };
        let out_shape = TensorShape::nchw(inp_shape.n, inp_shape.c, inp_shape.h, w_out);
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            out_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::DepthwiseConv1d(DepthwiseConv1dOp {
                input,
                weight,
                bias,
                output: out_id,
                kernel_size,
                stride,
                padding,
                dilation,
                causal,
                accumulate_fp32: true,
            }),
        });
        Ok(out_id)
    }

    /// Append a `Softmax` node along `axis`.
    pub fn softmax(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        axis: TensorAxis,
        scale: f32,
        causal_mask: bool,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            inp_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::Softmax(SoftmaxOp {
                input,
                output: out_id,
                axis,
                scale,
                causal_mask,
            }),
        });
        Ok(out_id)
    }

    /// Append a `ResidualAdd` skip-connection node (`alpha * lhs + beta * rhs`).
    #[allow(clippy::too_many_arguments)]
    pub fn residual_add(
        &mut self,
        name: impl Into<String>,
        lhs: TensorId,
        rhs: TensorId,
        alpha: f32,
        beta: f32,
        allow_inplace_lhs: bool,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let lhs_shape = self.get_tensor(lhs)?.shape;
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            lhs_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::ResidualAdd(ResidualAddOp {
                lhs,
                rhs,
                output: out_id,
                alpha,
                beta,
                allow_inplace_lhs,
            }),
        });
        Ok(out_id)
    }

    /// Append a fused tiled `FlashAttention` node (`(Q, K, V) -> O`) with FP32 online softmax.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention(
        &mut self,
        name: impl Into<String>,
        q: TensorId,
        k: TensorId,
        v: TensorId,
        scale: f32,
        mask: AttentionMaskKind,
        window_or_chunk_size: u16,
        alibi_slopes: bool,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let q_shape = self.get_tensor(q)?.shape;
        let name = name.into();
        let out_id = self.push_tensor(
            format!("{name}_out"),
            q_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name,
            op: H14Op::FlashAttention(FlashAttentionOp {
                q,
                k,
                v,
                output: out_id,
                scale,
                mask,
                window_or_chunk_size,
                accumulate_fp32: true,
                alibi_slopes,
            }),
        });
        Ok(out_id)
    }

    /// Append a W4A16/W4A8 `QuantizedMatMul` node in `Conv1x1` form, optionally lowering `bias`
    /// via an in-place broadcast `ResidualAdd` (preserving the 3-source `128 B` TD contract).
    #[allow(clippy::too_many_arguments)]
    pub fn quantized_conv1x1(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        weight_q4: TensorId,
        scale_zero: TensorId,
        bias: Option<TensorId>,
        group_size: QuantGroupSize,
        act_scale: f32,
        weight_global_scale: f32,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let wt_shape = self.get_tensor(weight_q4)?.shape;
        let out_shape = TensorShape::nchw(inp_shape.n, wt_shape.n, inp_shape.h, inp_shape.w);
        let name = name.into();
        let raw_out = self.push_tensor(
            format!("{name}_out"),
            out_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name: name.clone(),
            op: H14Op::QuantizedMatMul(QuantizedMatMulOp {
                form: MatMulForm::Conv1x1,
                input,
                weight_q4,
                scale_zero,
                output: raw_out,
                group_size,
                transpose_rhs: false,
                act_scale,
                weight_global_scale,
                accumulate_fp32: true,
            }),
        });
        if let Some(bias_id) = bias {
            self.residual_add(
                format!("{name}_bias"),
                raw_out,
                bias_id,
                1.0,
                1.0,
                true,
                out_dtype,
            )
        } else {
            Ok(raw_out)
        }
    }

    /// Append a W4A16/W4A8 `QuantizedMatMul` node in batched 2D `MatMul` form, optionally lowering
    /// `bias` via an in-place broadcast `ResidualAdd` (preserving the 3-source `128 B` TD contract).
    #[allow(clippy::too_many_arguments)]
    pub fn quantized_matmul(
        &mut self,
        name: impl Into<String>,
        input: TensorId,
        weight_q4: TensorId,
        scale_zero: TensorId,
        bias: Option<TensorId>,
        group_size: QuantGroupSize,
        transpose_rhs: bool,
        act_scale: f32,
        weight_global_scale: f32,
        out_dtype: DType,
    ) -> Result<TensorId, IrError> {
        let inp_shape = self.get_tensor(input)?.shape;
        let wt_shape = self.get_tensor(weight_q4)?.shape;
        let out_n = if transpose_rhs { wt_shape.h } else { wt_shape.w };
        let out_shape = TensorShape::nchw(inp_shape.n, inp_shape.c, inp_shape.h, out_n);
        let name = name.into();
        let raw_out = self.push_tensor(
            format!("{name}_out"),
            out_shape,
            out_dtype,
            MemoryRole::Activation,
            MemorySpace::H14Sram,
            None,
        )?;
        let node_id = self.next_node_id();
        self.nodes.push(H14Node {
            id: node_id,
            name: name.clone(),
            op: H14Op::QuantizedMatMul(QuantizedMatMulOp {
                form: MatMulForm::MatMul,
                input,
                weight_q4,
                scale_zero,
                output: raw_out,
                group_size,
                transpose_rhs,
                act_scale,
                weight_global_scale,
                accumulate_fp32: true,
            }),
        });
        if let Some(bias_id) = bias {
            self.residual_add(
                format!("{name}_bias"),
                raw_out,
                bias_id,
                1.0,
                1.0,
                true,
                out_dtype,
            )
        } else {
            Ok(raw_out)
        }
    }

    /// Mark an existing tensor as a graph output (DMA-out to `AneHostBo`).
    pub fn mark_output(&mut self, id: TensorId) -> Result<(), IrError> {
        let idx = id.0 as usize;
        let tensor = self.tensors.get_mut(idx).ok_or(IrError::UnknownTensor(id))?;
        if tensor.role == MemoryRole::Activation {
            tensor.role = MemoryRole::GraphOutput;
        }
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
        Ok(())
    }

    /// Finalize and validate the constructed [`H14Graph`].
    pub fn build(self) -> Result<H14Graph, IrError> {
        let graph = H14Graph {
            name: self.name,
            tensors: self.tensors,
            nodes: self.nodes,
            inputs: self.inputs,
            outputs: self.outputs,
        };
        graph.validate()?;
        Ok(graph)
    }
}

// ============================================================================
// Deterministic Reference (FP32) & H14G Simulated-FP16 Evaluators
// ============================================================================

/// Numerical execution mode for [`eval_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalPrecision {
    /// Full IEEE-754 binary32 ground-truth reference.
    Fp32Reference,
    /// Apple H14G ANE numeric contract: FP16 activations/weights, FP32 MAC/reduction
    /// accumulation, FP16 rounded outputs, and optional 256-segment activation LUT.
    H14Fp16AccumFp32,
}

#[inline]
fn maybe_quantize(x: f32, dtype: DType, precision: EvalPrecision) -> f32 {
    match (precision, dtype) {
        (EvalPrecision::H14Fp16AccumFp32, DType::Fp16) => quantize_f32_to_f16(x),
        (EvalPrecision::H14Fp16AccumFp32, DType::Int8) => x.round().clamp(-128.0, 127.0),
        (_, DType::Int4Sym) => x.round().clamp(-8.0, 7.0),
        (_, DType::UInt4Asym) => x.round().clamp(0.0, 15.0),
        _ => x,
    }
}

/// Evaluate an activation scalar in exact FP32 or H14G approximation mode.
#[must_use]
pub fn eval_activation_scalar(x: f32, kind: ActivationKind, approx: ActivationApprox) -> f32 {
    if kind == ActivationKind::Relu {
        return x.max(0.0);
    }
    match approx {
        ActivationApprox::ExactFp32 => eval_activation_exact_f32(x, kind),
        ActivationApprox::PolyTanh => match kind {
            ActivationKind::GeluExact | ActivationKind::GeluTanh => eval_gelu_tanh_f32(x),
            ActivationKind::Silu => eval_silu_f32(x),
            ActivationKind::Relu => x.max(0.0),
            ActivationKind::Sigmoid => eval_sigmoid_f32(x),
        },
        ActivationApprox::AneLut256 => eval_activation_lut256(x, kind),
    }
}

fn eval_activation_exact_f32(x: f32, kind: ActivationKind) -> f32 {
    match kind {
        ActivationKind::GeluExact => {
            let xd = f64::from(x);
            let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
            (0.5 * xd * (1.0 + erf_f64(xd * inv_sqrt2))) as f32
        }
        ActivationKind::GeluTanh => eval_gelu_tanh_f32(x),
        ActivationKind::Silu => eval_silu_f32(x),
        ActivationKind::Relu => x.max(0.0),
        ActivationKind::Sigmoid => eval_sigmoid_f32(x),
    }
}

fn eval_gelu_tanh_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    // sqrt(2 / pi) = 0.7978845608028654
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let inner = SQRT_2_OVER_PI * (xd + 0.044715 * xd * xd * xd);
    (0.5 * xd * (1.0 + inner.tanh())) as f32
}

fn eval_sigmoid_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    let sig = if xd >= 0.0 {
        1.0 / (1.0 + (-xd).exp())
    } else {
        let e = xd.exp();
        e / (1.0 + e)
    };
    sig as f32
}

fn eval_silu_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    let sig = if xd >= 0.0 {
        1.0 / (1.0 + (-xd).exp())
    } else {
        let e = xd.exp();
        e / (1.0 + e)
    };
    (xd * sig) as f32
}

/// 256-segment piecewise linear LUT matching H14G activation LUT behavior
/// (`[-6.0, 6.0]` for Gaussian-tail GELU; `[-11.0, 11.0]` for logistic-tail SiLU & Sigmoid; `<5e-4` everywhere).
fn eval_activation_lut256(x: f32, kind: ActivationKind) -> f32 {
    if kind == ActivationKind::Relu {
        return x.max(0.0);
    }
    const SEGMENTS: usize = 256;
    let (lo, hi) = match kind {
        ActivationKind::GeluExact | ActivationKind::GeluTanh => (-6.0f32, 6.0f32),
        ActivationKind::Silu | ActivationKind::Sigmoid => (-11.0f32, 11.0f32),
        ActivationKind::Relu => return x.max(0.0),
    };

    if x <= lo {
        return 0.0;
    }
    if x >= hi {
        return match kind {
            ActivationKind::Sigmoid => 1.0,
            _ => x,
        };
    }

    let step = (hi - lo) / (SEGMENTS as f32);
    let pos = (x - lo) / step;
    let idx = (pos.floor() as usize).min(SEGMENTS - 1);
    let frac = pos - (idx as f32);
    let x0 = lo + (idx as f32) * step;
    let x1 = x0 + step;
    let y0 = eval_activation_exact_f32(x0, kind);
    let y1 = eval_activation_exact_f32(x1, kind);
    y0 + frac * (y1 - y0)
}

/// Execute all nodes of a validated [`H14Graph`] in topological order.
///
/// External graph inputs are read from `inputs`; static weights use their embedded
/// `const_data_f32` (or `inputs` override if provided). Returns every produced tensor's
/// buffer keyed by [`TensorId`].
pub fn eval_graph(
    graph: &H14Graph,
    inputs: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<BTreeMap<TensorId, Vec<f32>>, IrError> {
    graph.validate()?;

    let mut env: BTreeMap<TensorId, Vec<f32>> = BTreeMap::new();

    for t in &graph.tensors {
        if let Some(provided) = inputs.get(&t.id) {
            let expected = t.shape.numel().unwrap_or(0);
            if provided.len() != expected {
                return Err(IrError::ShapeMismatch {
                    context: "eval_graph.input",
                    detail: format!(
                        "tensor `{}` expects {expected} elements, got {}",
                        t.name,
                        provided.len()
                    ),
                });
            }
            let buf: Vec<f32> = provided
                .iter()
                .map(|&v| maybe_quantize(v, t.dtype, precision))
                .collect();
            env.insert(t.id, buf);
        } else if let Some(ref cdata) = t.const_data_f32 {
            let buf: Vec<f32> = cdata
                .iter()
                .map(|&v| maybe_quantize(v, t.dtype, precision))
                .collect();
            env.insert(t.id, buf);
        }
    }

    for &inp in &graph.inputs {
        if !env.contains_key(&inp) {
            return Err(IrError::MissingInputData(inp));
        }
    }

    for node in &graph.nodes {
        let out_vec = eval_single_op(graph, &node.op, &env, precision)?;
        env.insert(node.op.output(), out_vec);
    }

    Ok(env)
}

fn eval_single_op(
    graph: &H14Graph,
    op: &H14Op,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    match op {
        H14Op::MatMulConv1x1(m) => eval_matmul_conv1x1(graph, m, env, precision),
        H14Op::LayerNorm(ln) => eval_layer_norm(graph, ln, env, precision),
        H14Op::Activation(act) => eval_activation_op(graph, act, env, precision),
        H14Op::Softmax(sm) => eval_softmax_op(graph, sm, env, precision),
        H14Op::ResidualAdd(add) => eval_residual_add(graph, add, env, precision),
        H14Op::DepthwiseConv1d(dw) => eval_depthwise_conv1d(graph, dw, env, precision),
        H14Op::FlashAttention(fa) => eval_flash_attention(graph, fa, env, precision),
        H14Op::QuantizedMatMul(qm) => eval_quantized_matmul(graph, qm, env, precision),
    }
}

fn eval_matmul_conv1x1(
    graph: &H14Graph,
    op: &MatMulConv1x1Op,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let inp_desc = graph.require_tensor(op.input)?;
    let wt_desc = graph.require_tensor(op.weight)?;
    let out_desc = graph.require_tensor(op.output)?;
    let inp = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;
    let wt = env.get(&op.weight).ok_or(IrError::MissingInputData(op.weight))?;
    let bias = match op.bias {
        Some(bid) => Some(env.get(&bid).ok_or(IrError::MissingInputData(bid))?),
        None => None,
    };

    let out_numel = out_desc
        .shape
        .numel()
        .ok_or(IrError::SizeOverflow("MatMulConv1x1 output numel"))?;
    let mut out = vec![0.0f32; out_numel];
    let int8_mac = precision == EvalPrecision::H14Fp16AccumFp32
        && inp_desc.dtype == DType::Int8
        && wt_desc.dtype == DType::Int8;

    match op.form {
        MatMulForm::Conv1x1 => {
            let b_cnt = inp_desc.shape.n;
            let c_in = inp_desc.shape.c;
            let h = inp_desc.shape.h;
            let w = inp_desc.shape.w;
            let c_out = wt_desc.shape.n;
            let spatial = h * w;

            for b in 0..b_cnt {
                for co in 0..c_out {
                    let b_val = bias.map_or(0.0f32, |bv| bv[co]);
                    let w_row = co * c_in;
                    let out_plane = (b * c_out + co) * spatial;
                    for s in 0..spatial {
                        let acc = if int8_mac {
                            let mut acc_i32 = 0i32;
                            for ci in 0..c_in {
                                let x_val = inp[(b * c_in + ci) * spatial + s]
                                    .round()
                                    .clamp(-128.0, 127.0)
                                    as i32;
                                let w_val = wt[w_row + ci].round().clamp(-128.0, 127.0) as i32;
                                acc_i32 = acc_i32.saturating_add(x_val * w_val);
                            }
                            acc_i32 as f32
                        } else {
                            let mut acc_f = 0.0f32;
                            for ci in 0..c_in {
                                let x_val = inp[(b * c_in + ci) * spatial + s];
                                let w_val = wt[w_row + ci];
                                if op.accumulate_fp32 || precision == EvalPrecision::Fp32Reference {
                                    acc_f += x_val * w_val;
                                } else {
                                    acc_f = quantize_f32_to_f16(
                                        acc_f + quantize_f32_to_f16(x_val * w_val),
                                    );
                                }
                            }
                            acc_f
                        };
                        let val = acc * op.weight_scale + b_val;
                        out[out_plane + s] = maybe_quantize(val, out_desc.dtype, precision);
                    }
                }
            }
        }
        MatMulForm::MatMul => {
            let b_cnt = inp_desc.shape.n;
            let h_cnt = inp_desc.shape.c;
            let m = inp_desc.shape.h;
            let k = inp_desc.shape.w;
            let n = out_desc.shape.w;

            for b in 0..b_cnt {
                let wb = if wt_desc.shape.n == 1 { 0 } else { b };
                for h in 0..h_cnt {
                    let wh = if wt_desc.shape.c == 1 { 0 } else { h };
                    let a_base = (b * h_cnt + h) * (m * k);
                    let w_base = (wb * wt_desc.shape.c + wh) * (wt_desc.shape.h * wt_desc.shape.w);
                    let o_base = (b * h_cnt + h) * (m * n);

                    for i in 0..m {
                        for j in 0..n {
                            let acc = if int8_mac {
                                let mut acc_i32 = 0i32;
                                for p in 0..k {
                                    let a_val = inp[a_base + i * k + p]
                                        .round()
                                        .clamp(-128.0, 127.0)
                                        as i32;
                                    let w_raw = if op.transpose_rhs {
                                        wt[w_base + j * k + p]
                                    } else {
                                        wt[w_base + p * n + j]
                                    };
                                    let w_val = w_raw.round().clamp(-128.0, 127.0) as i32;
                                    acc_i32 = acc_i32.saturating_add(a_val * w_val);
                                }
                                acc_i32 as f32
                            } else {
                                let mut acc_f = 0.0f32;
                                for p in 0..k {
                                    let a_val = inp[a_base + i * k + p];
                                    let w_val = if op.transpose_rhs {
                                        wt[w_base + j * k + p]
                                    } else {
                                        wt[w_base + p * n + j]
                                    };
                                    if op.accumulate_fp32
                                        || precision == EvalPrecision::Fp32Reference
                                    {
                                        acc_f += a_val * w_val;
                                    } else {
                                        acc_f = quantize_f32_to_f16(
                                            acc_f + quantize_f32_to_f16(a_val * w_val),
                                        );
                                    }
                                }
                                acc_f
                            };
                            let b_val = bias.map_or(0.0f32, |bv| bv[j]);
                            let val = acc * op.weight_scale + b_val;
                            out[o_base + i * n + j] =
                                maybe_quantize(val, out_desc.dtype, precision);
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

fn axis_strides(shape: TensorShape, axis: TensorAxis) -> (usize, usize, usize) {
    let dims = shape.dims();
    let ax = axis as usize;
    let outer: usize = dims[..ax].iter().product();
    let axis_len = dims[ax];
    let inner: usize = dims[ax + 1..].iter().product();
    (outer, axis_len, inner)
}

fn eval_layer_norm(
    graph: &H14Graph,
    op: &LayerNormOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let inp_desc = graph.require_tensor(op.input)?;
    let out_desc = graph.require_tensor(op.output)?;
    let inp = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;
    let gamma = match op.gamma {
        Some(gid) => Some(env.get(&gid).ok_or(IrError::MissingInputData(gid))?),
        None => None,
    };
    let beta = match op.beta {
        Some(bid) => Some(env.get(&bid).ok_or(IrError::MissingInputData(bid))?),
        None => None,
    };

    let (outer, axis_len, inner) = axis_strides(inp_desc.shape, op.axis);
    let mut out = vec![0.0f32; inp.len()];
    let inv_len = 1.0f64 / (axis_len as f64);

    for o in 0..outer {
        for inn in 0..inner {
            let base = o * axis_len * inner + inn;
            let mean = if op.rms_norm {
                0.0f64
            } else {
                let mut sum = 0.0f64;
                for a in 0..axis_len {
                    sum += f64::from(inp[base + a * inner]);
                }
                sum * inv_len
            };

            let mut var_sum = 0.0f64;
            for a in 0..axis_len {
                let diff = f64::from(inp[base + a * inner]) - mean;
                var_sum += diff * diff;
            }
            let var = var_sum * inv_len;
            let inv_std = 1.0f64 / (var + f64::from(op.eps)).sqrt();

            for a in 0..axis_len {
                let idx = base + a * inner;
                let norm = (f64::from(inp[idx]) - mean) * inv_std;
                let g = gamma.map_or(1.0f64, |gv| f64::from(gv[a]));
                let b = beta.map_or(0.0f64, |bv| f64::from(bv[a]));
                let val = (norm * g + b) as f32;
                out[idx] = maybe_quantize(val, out_desc.dtype, precision);
            }
        }
    }

    Ok(out)
}

fn eval_activation_op(
    graph: &H14Graph,
    op: &ActivationOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let out_desc = graph.require_tensor(op.output)?;
    let inp = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;
    let effective_approx = match precision {
        EvalPrecision::Fp32Reference => ActivationApprox::ExactFp32,
        EvalPrecision::H14Fp16AccumFp32 => op.approx,
    };

    let out = inp
        .iter()
        .map(|&x| {
            let y = eval_activation_scalar(x, op.kind, effective_approx);
            maybe_quantize(y, out_desc.dtype, precision)
        })
        .collect();
    Ok(out)
}

fn eval_softmax_op(
    graph: &H14Graph,
    op: &SoftmaxOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let inp_desc = graph.require_tensor(op.input)?;
    let out_desc = graph.require_tensor(op.output)?;
    let inp = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;

    let (outer, axis_len, inner) = axis_strides(inp_desc.shape, op.axis);
    let mut out = vec![0.0f32; inp.len()];
    let h_dim = inp_desc.shape.h;
    let scale = f64::from(op.scale);

    for o in 0..outer {
        let row_h = if op.causal_mask { o % h_dim } else { axis_len };
        for inn in 0..inner {
            let base = o * axis_len * inner + inn;
            let mut max_val = f64::NEG_INFINITY;
            for a in 0..axis_len {
                if op.causal_mask && a > row_h {
                    continue;
                }
                let v = f64::from(inp[base + a * inner]) * scale;
                if v > max_val {
                    max_val = v;
                }
            }

            let mut exps = vec![0.0f64; axis_len];
            let mut sum = 0.0f64;
            for (a, slot) in exps.iter_mut().enumerate() {
                if op.causal_mask && a > row_h {
                    *slot = 0.0;
                    continue;
                }
                let e = (f64::from(inp[base + a * inner]) * scale - max_val).exp();
                *slot = e;
                sum += e;
            }

            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for (a, &e) in exps.iter().enumerate() {
                let val = (e * inv_sum) as f32;
                out[base + a * inner] = maybe_quantize(val, out_desc.dtype, precision);
            }
        }
    }

    Ok(out)
}

fn eval_residual_add(
    graph: &H14Graph,
    op: &ResidualAddOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let lhs_desc = graph.require_tensor(op.lhs)?;
    let rhs_desc = graph.require_tensor(op.rhs)?;
    let out_desc = graph.require_tensor(op.output)?;
    let lhs = env.get(&op.lhs).ok_or(IrError::MissingInputData(op.lhs))?;
    let rhs = env.get(&op.rhs).ok_or(IrError::MissingInputData(op.rhs))?;

    let ls = lhs_desc.shape;
    let rs = rhs_desc.shape;
    let mut out = vec![0.0f32; lhs.len()];

    for n in 0..ls.n {
        let rn = if rs.n == 1 { 0 } else { n };
        for c in 0..ls.c {
            let rc = if rs.c == 1 { 0 } else { c };
            for h in 0..ls.h {
                let rh = if rs.h == 1 { 0 } else { h };
                for w in 0..ls.w {
                    let rw = if rs.w == 1 { 0 } else { w };
                    let li = ls.flat_index(n, c, h, w);
                    let ri = rs.flat_index(rn, rc, rh, rw);
                    let val = op.alpha * lhs[li] + op.beta * rhs[ri];
                    out[li] = maybe_quantize(val, out_desc.dtype, precision);
                }
            }
        }
    }

    Ok(out)
}

fn eval_depthwise_conv1d(
    graph: &H14Graph,
    op: &DepthwiseConv1dOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let inp_desc = graph.require_tensor(op.input)?;
    let wt_desc = graph.require_tensor(op.weight)?;
    let out_desc = graph.require_tensor(op.output)?;
    let inp = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;
    let wt = env.get(&op.weight).ok_or(IrError::MissingInputData(op.weight))?;
    let bias = match op.bias {
        Some(bid) => Some(env.get(&bid).ok_or(IrError::MissingInputData(bid))?),
        None => None,
    };

    let n_cnt = inp_desc.shape.n;
    let c_cnt = inp_desc.shape.c;
    let h_cnt = inp_desc.shape.h;
    let w_in = inp_desc.shape.w;
    let w_out = out_desc.shape.w;
    let k = op.kernel_size;
    let left_pad = op.padding as isize;
    let int8_mac = precision == EvalPrecision::H14Fp16AccumFp32
        && inp_desc.dtype == DType::Int8
        && wt_desc.dtype == DType::Int8;

    let out_numel = out_desc
        .shape
        .numel()
        .ok_or(IrError::SizeOverflow("DepthwiseConv1d output numel"))?;
    let mut out = vec![0.0f32; out_numel];

    for n in 0..n_cnt {
        for c in 0..c_cnt {
            let b_val = bias.map_or(0.0f32, |bv| bv[c]);
            let w_base = c * k;
            for h in 0..h_cnt {
                for ow in 0..w_out {
                    let acc = if int8_mac {
                        let mut acc_i32 = 0i32;
                        for ki in 0..k {
                            let iw = (ow * op.stride + ki * op.dilation) as isize - left_pad;
                            if iw >= 0 && (iw as usize) < w_in {
                                let xi = inp_desc.shape.flat_index(n, c, h, iw as usize);
                                let xv = inp[xi].round().clamp(-128.0, 127.0) as i32;
                                let wv = wt[w_base + ki].round().clamp(-128.0, 127.0) as i32;
                                acc_i32 = acc_i32.saturating_add(xv * wv);
                            }
                        }
                        acc_i32 as f32
                    } else {
                        let mut acc_f = 0.0f32;
                        for ki in 0..k {
                            let iw = (ow * op.stride + ki * op.dilation) as isize - left_pad;
                            if iw >= 0 && (iw as usize) < w_in {
                                let xi = inp_desc.shape.flat_index(n, c, h, iw as usize);
                                let xv = inp[xi];
                                let wv = wt[w_base + ki];
                                if op.accumulate_fp32 || precision == EvalPrecision::Fp32Reference {
                                    acc_f += xv * wv;
                                } else {
                                    acc_f = quantize_f32_to_f16(
                                        acc_f + quantize_f32_to_f16(xv * wv),
                                    );
                                }
                            }
                        }
                        acc_f
                    };
                    let oi = out_desc.shape.flat_index(n, c, h, ow);
                    out[oi] = maybe_quantize(acc + b_val, out_desc.dtype, precision);
                }
            }
        }
    }

    Ok(out)
}

fn eval_flash_attention(
    graph: &H14Graph,
    op: &FlashAttentionOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let q_desc = graph.require_tensor(op.q)?;
    let k_desc = graph.require_tensor(op.k)?;
    let out_desc = graph.require_tensor(op.output)?;
    let q = env.get(&op.q).ok_or(IrError::MissingInputData(op.q))?;
    let k = env.get(&op.k).ok_or(IrError::MissingInputData(op.k))?;
    let v = env.get(&op.v).ok_or(IrError::MissingInputData(op.v))?;

    let (b_cnt, h_q, s_q, d_head) = (
        q_desc.shape.n,
        q_desc.shape.c,
        q_desc.shape.h,
        q_desc.shape.w,
    );
    let h_kv = k_desc.shape.c;
    let s_kv = k_desc.shape.h;
    let gqa_ratio = h_q / h_kv;

    let out_numel = out_desc
        .shape
        .numel()
        .ok_or(IrError::SizeOverflow("FlashAttention output numel"))?;
    let mut out = vec![0.0f32; out_numel];

    match precision {
        EvalPrecision::Fp32Reference => {
            // Exact materialized f64 reference softmax((Q @ K^T) * scale + mask + alibi) @ V.
            let scale_f64 = f64::from(op.scale);
            let mut scores = vec![f64::NEG_INFINITY; s_kv];
            let mut probs = vec![0.0f64; s_kv];

            for b in 0..b_cnt {
                for hq in 0..h_q {
                    let hkv = hq / gqa_ratio;
                    let slope = if op.alibi_slopes {
                        flash_attention_alibi_slope(hq, h_q)
                    } else {
                        0.0
                    };
                    let q_head = (b * h_q + hq) * s_q * d_head;
                    let kv_head = (b * h_kv + hkv) * s_kv * d_head;
                    let o_head = q_head;

                    for qi in 0..s_q {
                        let q_abs = qi + s_kv.saturating_sub(s_q);
                        let mut m_max = f64::NEG_INFINITY;
                        for (kvi, slot) in scores.iter_mut().enumerate() {
                            if flash_attention_is_masked(
                                op.mask,
                                qi,
                                kvi,
                                s_q,
                                s_kv,
                                op.window_or_chunk_size,
                            ) {
                                *slot = f64::NEG_INFINITY;
                                continue;
                            }
                            let mut dot = 0.0f64;
                            for r in 0..d_head {
                                dot += f64::from(q[q_head + qi * d_head + r])
                                    * f64::from(k[kv_head + kvi * d_head + r]);
                            }
                            let mut logit = dot * scale_f64;
                            if op.alibi_slopes {
                                logit -= slope * (q_abs.abs_diff(kvi) as f64);
                            }
                            *slot = logit;
                            if logit > m_max {
                                m_max = logit;
                            }
                        }

                        if !m_max.is_finite() {
                            for r in 0..d_head {
                                out[o_head + qi * d_head + r] = 0.0;
                            }
                            continue;
                        }

                        let mut l_sum = 0.0f64;
                        for (kvi, &sc) in scores.iter().enumerate() {
                            if sc.is_finite() {
                                let p = (sc - m_max).exp();
                                probs[kvi] = p;
                                l_sum += p;
                            } else {
                                probs[kvi] = 0.0;
                            }
                        }
                        let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                        for r in 0..d_head {
                            let mut acc = 0.0f64;
                            for (kvi, &p) in probs.iter().enumerate() {
                                if p != 0.0 {
                                    acc += p * f64::from(v[kv_head + kvi * d_head + r]);
                                }
                            }
                            out[o_head + qi * d_head + r] = (acc * inv_l) as f32;
                        }
                    }
                }
            }
        }
        EvalPrecision::H14Fp16AccumFp32 => {
            // Exact FlashAttention-2 online softmax with FP32 running (m_i, l_i, O_acc) and
            // FP16-quantized P_tilde weights into the H14G FP16 MAC array (matching sim.rs 0 ULP).
            let quantize_p = q_desc.dtype == DType::Fp16;
            let mut s_row = vec![f32::NEG_INFINITY; s_kv];
            let mut o_acc = vec![0.0f32; d_head];

            for b in 0..b_cnt {
                for hq in 0..h_q {
                    let hkv = hq / gqa_ratio;
                    let slope = if op.alibi_slopes {
                        flash_attention_alibi_slope(hq, h_q) as f32
                    } else {
                        0.0
                    };
                    let q_head = (b * h_q + hq) * s_q * d_head;
                    let kv_head = (b * h_kv + hkv) * s_kv * d_head;
                    let o_head = q_head;

                    for qi in 0..s_q {
                        let q_abs = qi + s_kv.saturating_sub(s_q);
                        let mut m_block = f32::NEG_INFINITY;
                        for (kvi, slot) in s_row.iter_mut().enumerate() {
                            if flash_attention_is_masked(
                                op.mask,
                                qi,
                                kvi,
                                s_q,
                                s_kv,
                                op.window_or_chunk_size,
                            ) {
                                *slot = f32::NEG_INFINITY;
                                continue;
                            }
                            let mut dot = 0.0f32;
                            for r in 0..d_head {
                                dot += q[q_head + qi * d_head + r] * k[kv_head + kvi * d_head + r];
                            }
                            let mut logit = dot * op.scale;
                            if op.alibi_slopes {
                                logit -= slope * (q_abs.abs_diff(kvi) as f32);
                            }
                            *slot = logit;
                            if logit > m_block {
                                m_block = logit;
                            }
                        }

                        o_acc.fill(0.0);
                        let mut l_sum = 0.0f32;
                        if m_block.is_finite() {
                            for (kvi, &sc) in s_row.iter().enumerate() {
                                if !sc.is_finite() {
                                    continue;
                                }
                                let p_raw = (sc - m_block).exp();
                                let p_mat = if quantize_p {
                                    quantize_f32_to_f16(p_raw)
                                } else {
                                    p_raw
                                };
                                l_sum += p_mat;
                                if p_mat != 0.0 {
                                    for (r, acc_slot) in o_acc.iter_mut().enumerate() {
                                        *acc_slot += p_mat * v[kv_head + kvi * d_head + r];
                                    }
                                }
                            }
                        }

                        let inv_l = if l_sum > 0.0 { 1.0f32 / l_sum } else { 0.0f32 };
                        for (r, &acc_val) in o_acc.iter().enumerate() {
                            out[o_head + qi * d_head + r] =
                                maybe_quantize(acc_val * inv_l, out_desc.dtype, precision);
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

fn eval_quantized_matmul(
    graph: &H14Graph,
    op: &QuantizedMatMulOp,
    env: &BTreeMap<TensorId, Vec<f32>>,
    precision: EvalPrecision,
) -> Result<Vec<f32>, IrError> {
    let inp_desc = graph.require_tensor(op.input)?;
    let wt_desc = graph.require_tensor(op.weight_q4)?;
    let out_desc = graph.require_tensor(op.output)?;
    let inp = env.get(&op.input).ok_or(IrError::MissingInputData(op.input))?;
    let wt = env
        .get(&op.weight_q4)
        .ok_or(IrError::MissingInputData(op.weight_q4))?;
    let sz = env
        .get(&op.scale_zero)
        .ok_or(IrError::MissingInputData(op.scale_zero))?;

    let dims = op.extract_dims(graph)?;
    let group_elems = op.group_size.resolve(dims.k);
    let asym = wt_desc.dtype == DType::UInt4Asym;
    let sz_planes = if asym { 2 } else { 1 };
    let global_scale = op.act_scale * op.weight_global_scale;
    let quant_w_f16 = precision == EvalPrecision::H14Fp16AccumFp32;

    let out_numel = out_desc
        .shape
        .numel()
        .ok_or(IrError::SizeOverflow("QuantizedMatMul output numel"))?;
    let mut out = vec![0.0f32; out_numel];

    let dequant_w = |q_raw: f32, n_idx: usize, k_idx: usize| -> f32 {
        let g = k_idx / group_elems;
        let q = if asym {
            q_raw.round().clamp(0.0, 15.0)
        } else {
            q_raw.round().clamp(-8.0, 7.0)
        };
        let s = sz[g * sz_planes * dims.n + n_idx];
        let neg_zp_s = if asym {
            sz[(g * 2 + 1) * dims.n + n_idx]
        } else {
            0.0f32
        };
        let w = q * s + neg_zp_s;
        if quant_w_f16 {
            quantize_f32_to_f16(w)
        } else {
            w
        }
    };

    match op.form {
        MatMulForm::Conv1x1 => {
            let b_cnt = inp_desc.shape.n;
            let c_in = dims.k;
            let c_out = dims.n;
            let spatial = dims.m;

            for b in 0..b_cnt {
                for co in 0..c_out {
                    let w_row = co * c_in;
                    let out_plane = (b * c_out + co) * spatial;
                    for s in 0..spatial {
                        let mut acc = 0.0f32;
                        for ci in 0..c_in {
                            let x_val = inp[(b * c_in + ci) * spatial + s];
                            let w_hat = dequant_w(wt[w_row + ci], co, ci);
                            acc += x_val * w_hat;
                        }
                        out[out_plane + s] =
                            maybe_quantize(acc * global_scale, out_desc.dtype, precision);
                    }
                }
            }
        }
        MatMulForm::MatMul => {
            let b_cnt = inp_desc.shape.n;
            let h_cnt = inp_desc.shape.c;
            let m = dims.m;
            let k = dims.k;
            let n = dims.n;

            for b in 0..b_cnt {
                for h in 0..h_cnt {
                    let a_base = (b * h_cnt + h) * (m * k);
                    let o_base = (b * h_cnt + h) * (m * n);
                    for i in 0..m {
                        for j in 0..n {
                            let mut acc = 0.0f32;
                            for p in 0..k {
                                let a_val = inp[a_base + i * k + p];
                                let q_raw = if op.transpose_rhs {
                                    wt[j * k + p]
                                } else {
                                    wt[p * n + j]
                                };
                                let w_hat = dequant_w(q_raw, j, p);
                                acc += a_val * w_hat;
                            }
                            out[o_base + i * n + j] =
                                maybe_quantize(acc * global_scale, out_desc.dtype, precision);
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Deterministic Canonical StencilANE 5-Op Micro-Transformer Block Builder
// ============================================================================

/// Deterministic SplitMix64 generator for reproducible zero-dependency weight initialization.
#[must_use]
pub fn deterministic_weights_f32(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // Map top 24 bits uniformly into [-1.0, 1.0].
        let unit = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

/// Build a canonical validated Week-4 StencilANE micro-transformer block exercising
/// ALL 5 kill-gate operators (`LayerNorm`, `MatMul/Conv1x1`, `GELU/SiLU`, `Softmax`,
/// `ResidualAdd`) in native ANE `[1, C, 1, S]` FP16 layout.
///
/// Topology:
/// `x -> LayerNorm(C) -> Conv1x1(C -> FFN) -> Activation(GELU/SiLU) -> Softmax(C) -> Conv1x1(FFN -> C) -> ResidualAdd(x, .)`
pub fn build_stencil_ane_five_op_block(
    seq_len: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    activation: ActivationKind,
    approx: ActivationApprox,
) -> Result<H14Graph, IrError> {
    let mut b = H14GraphBuilder::new(format!(
        "stencil_ane_5op_s{seq_len}_c{hidden_dim}_f{ffn_dim}"
    ));

    let x = b.input(
        "x_in",
        TensorShape::seq_channels(1, hidden_dim, seq_len),
        DType::Fp16,
    )?;

    let gamma = b.weight(
        "ln_gamma",
        TensorShape::channel_vec(hidden_dim),
        DType::Fp16,
        Some(vec![1.0f32; hidden_dim]),
    )?;
    let beta = b.weight(
        "ln_beta",
        TensorShape::channel_vec(hidden_dim),
        DType::Fp16,
        Some(vec![0.0f32; hidden_dim]),
    )?;

    let up_scale = 1.0 / (hidden_dim as f32).sqrt();
    let w_up = b.weight(
        "w_up_conv1x1",
        TensorShape::conv1x1_weight(ffn_dim, hidden_dim),
        DType::Fp16,
        Some(deterministic_weights_f32(0x14_0001, ffn_dim * hidden_dim, up_scale)),
    )?;
    let b_up = b.weight(
        "b_up",
        TensorShape::channel_vec(ffn_dim),
        DType::Fp16,
        Some(deterministic_weights_f32(0x14_0002, ffn_dim, 0.05)),
    )?;

    let down_scale = 1.0 / (ffn_dim as f32).sqrt();
    let w_down = b.weight(
        "w_down_conv1x1",
        TensorShape::conv1x1_weight(hidden_dim, ffn_dim),
        DType::Fp16,
        Some(deterministic_weights_f32(0x14_0003, hidden_dim * ffn_dim, down_scale)),
    )?;
    let b_down = b.weight(
        "b_down",
        TensorShape::channel_vec(hidden_dim),
        DType::Fp16,
        Some(deterministic_weights_f32(0x14_0004, hidden_dim, 0.02)),
    )?;

    let h_ln = b.layer_norm(
        "ln0",
        x,
        Some(gamma),
        Some(beta),
        TensorAxis::C,
        1e-5,
        false,
        DType::Fp16,
    )?;
    let h_up = b.conv1x1("proj_up", h_ln, w_up, Some(b_up), DType::Fp16)?;
    let h_act = b.activation("ffn_act", h_up, activation, approx, DType::Fp16)?;
    let h_prob = b.softmax("gate_softmax", h_act, TensorAxis::C, 1.0, false, DType::Fp16)?;
    let h_down = b.conv1x1("proj_down", h_prob, w_down, Some(b_down), DType::Fp16)?;
    let y = b.residual_add("res_add", h_down, x, 1.0, 1.0, true, DType::Fp16)?;
    b.mark_output(y)?;
    b.build()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee754_f16_roundtrip_specials_subnormals_and_ties_to_even() {
        // Signed zeros
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert!(f16_bits_to_f32(0x8000).is_sign_negative());
        assert_eq!(f16_ulp_distance(0x0000, 0x8000), Some(0));

        // Exact normals
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff); // max finite f16
        assert_eq!(f16_bits_to_f32(0x7bff), 65504.0);

        // Overflow -> Inf
        assert_eq!(f32_to_f16_bits(65536.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(-1e10), 0xfc00);
        assert!(f16_bits_to_f32(0x7c00).is_infinite());

        // NaN
        let nan_bits = f32_to_f16_bits(f32::NAN);
        assert!(f16_bits_to_f32(nan_bits).is_nan());
        assert_eq!(f16_ulp_distance(nan_bits, 0x3c00), None);

        // Smallest positive f16 subnormal: 2^-24
        let min_sub = f32::from_bits(0x3380_0000); // 2^-24
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f16_bits_to_f32(0x0001), min_sub);

        // Round-to-nearest-even tie check around 1.0:
        // ULP at 1.0 in f16 is 2^-10 = 1/1024; half-ULP is 2^-11 = 1/2048.
        // 1.0 + 2^-11 ties between 0x3c00 (even) and 0x3c01 (odd) -> 0x3c00.
        assert_eq!(f32_to_f16_bits(1.0 + 1.0 / 2048.0), 0x3c00);
        // 1.0 + 3 * 2^-11 ties between 0x3c01 (odd) and 0x3c02 (even) -> 0x3c02.
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 / 2048.0), 0x3c02);

        // ULP distance across 1.0 and across 0.0
        assert_eq!(f16_ulp_distance(0x3c00, 0x3c02), Some(2));
        assert_eq!(f16_ulp_distance(0x0001, 0x8001), Some(2));

        // Pack/unpack LE bytes
        let vals = [0.0f32, 1.0, -3.5, 65504.0];
        let packed = pack_f32_slice_to_f16_le(&vals);
        assert_eq!(packed.len(), 8);
        let unpacked = unpack_f16_le_to_f32(&packed).expect("unpack");
        assert_eq!(unpacked, vals);
    }

    #[test]
    fn erf_f64_matches_reference_values() {
        let cases = [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
            (-1.5, -0.966_105_146_475_310_8),
        ];
        for (x, expected) in cases {
            let got = erf_f64(x);
            assert!(
                (got - expected).abs() < 2e-7,
                "erf({x}): got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn all_five_stencil_ops_validate_and_match_fp32_reference_within_fp16_bounds() {
        let graph = build_stencil_ane_five_op_block(
            32,
            64,
            128,
            ActivationKind::GeluTanh,
            ActivationApprox::PolyTanh,
        )
        .expect("build 5-op block");

        let summary = graph.validate().expect("validate 5-op block");
        assert!(summary.covers_all_five_stencil_ops);
        assert_eq!(summary.distinct_opcodes.len(), 5);
        assert_eq!(summary.agx_gpu_vram_bytes, 0);
        assert!(summary.total_flops > 0);

        let x_id = graph.inputs[0];
        let y_id = graph.outputs[0];
        let x_data = deterministic_weights_f32(0xCAFE_BABE, 64 * 32, 0.8);

        let mut inputs = BTreeMap::new();
        inputs.insert(x_id, x_data);

        let ref_env = eval_graph(&graph, &inputs, EvalPrecision::Fp32Reference).expect("fp32 ref");
        let h14_env =
            eval_graph(&graph, &inputs, EvalPrecision::H14Fp16AccumFp32).expect("h14 fp16");

        let metrics = compare_tensors_f32(&h14_env[&y_id], &ref_env[&y_id]).expect("compare");
        assert!(metrics.all_finite);
        assert!(
            metrics.max_abs_err < 5e-3,
            "unexpected FP16 drift: max_abs_err={}",
            metrics.max_abs_err
        );
        assert!(
            metrics.cosine_similarity > 0.9999,
            "cosine similarity too low: {}",
            metrics.cosine_similarity
        );
    }

    #[test]
    fn matmul_2d_silu_causal_softmax_and_broadcast_residual_are_exact() {
        let mut b = H14GraphBuilder::new("matmul_silu_causal_softmax");
        let a = b.input("a", TensorShape::matrix2d(4, 8), DType::Fp16).unwrap();
        let w = b
            .weight(
                "w",
                TensorShape::matrix2d(4, 8),
                DType::Fp16,
                Some(deterministic_weights_f32(77, 32, 0.5)),
            )
            .unwrap();
        let bias = b
            .weight(
                "bias",
                TensorShape::nchw(1, 1, 1, 4),
                DType::Fp16,
                Some(vec![0.1, -0.1, 0.05, 0.0]),
            )
            .unwrap();
        let scores = b
            .matmul("qk", a, w, Some(bias), true, 0.5, DType::Fp16)
            .unwrap();
        let probs = b
            .softmax("causal_sm", scores, TensorAxis::W, 1.0, true, DType::Fp16)
            .unwrap();
        let act = b
            .silu("silu", probs, ActivationApprox::ExactFp32, DType::Fp16)
            .unwrap();
        let skip = b
            .weight(
                "row_bias",
                TensorShape::nchw(1, 1, 1, 4),
                DType::Fp16,
                Some(vec![0.25, 0.25, 0.25, 0.25]),
            )
            .unwrap();
        let out = b
            .residual_add("add_broadcast", act, skip, 1.0, 1.0, true, DType::Fp16)
            .unwrap();
        b.mark_output(out).unwrap();
        let graph = b.build().unwrap();

        let mut inputs = BTreeMap::new();
        inputs.insert(a, deterministic_weights_f32(99, 32, 1.0));
        let ref_env = eval_graph(&graph, &inputs, EvalPrecision::Fp32Reference).unwrap();

        // Verify causal softmax rows sum to 1 and strictly mask upper triangle (w > h).
        let sm = &ref_env[&probs];
        for row in 0..4 {
            let mut sum = 0.0f32;
            for col in 0..4 {
                let val = sm[row * 4 + col];
                if col > row {
                    assert_eq!(val, 0.0, "upper triangle ({row},{col}) must be 0");
                }
                sum += val;
            }
            assert!((sum - 1.0).abs() < 1e-6, "row {row} sum={sum}");
        }

        let h14_env = eval_graph(&graph, &inputs, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let metrics = compare_tensors_f32(&h14_env[&out], &ref_env[&out]).unwrap();
        assert!(metrics.all_finite);
        assert!(metrics.max_abs_err < 3e-3);
        assert!(metrics.max_f16_ulp <= 4);
    }

    #[test]
    fn validator_rejects_agx_vram_and_ssa_violations() {
        let mut graph = build_stencil_ane_five_op_block(
            8,
            16,
            32,
            ActivationKind::Silu,
            ActivationApprox::AneLut256,
        )
        .unwrap();

        // Inject forbidden AGX GPU VRAM memory space.
        graph.tensors[0].memory_space = MemorySpace::AgxGpuVram;
        assert!(matches!(
            graph.validate(),
            Err(IrError::ForbiddenAgxGpuVram { .. })
        ));
        graph.tensors[0].memory_space = MemorySpace::AneHostBo;
        assert!(graph.validate().is_ok());

        // Reverse node order -> SSA use-before-def must fail.
        graph.nodes.reverse();
        assert!(matches!(
            graph.validate(),
            Err(IrError::SsaViolation { .. })
        ));
    }

    #[test]
    fn shape_alignment_respects_64b_row_stride_packed_1x1_and_16kib_host_bo() {
        let s = TensorShape::seq_channels(1, 32, 17); // 17 fp16 = 34 B -> 64 B aligned row
        assert_eq!(s.row_stride_bytes(DType::Fp16), Some(64));
        assert_eq!(s.plane_stride_bytes(DType::Fp16), Some(64));
        assert_eq!(s.ane_padded_bytes(DType::Fp16), Some(32 * 64));
        assert_eq!(s.host_bo_bytes(DType::Fp16), Some(M2_PAGE_SIZE));

        // 1x1 Conv1x1 weight [2048, 512, 1, 1] packs along C (2 MiB, NOT 64 MiB spatial bloat).
        let w = TensorShape::conv1x1_weight(2048, 512);
        assert_eq!(w.ane_padded_bytes(DType::Fp16), Some(2 * 1024 * 1024));
        assert_eq!(w.host_bo_bytes(DType::Fp16), Some(2 * 1024 * 1024));

        // 1D per-channel parameter [1, 512, 1, 1] packs to 1024 B.
        let v = TensorShape::channel_vec(512);
        assert_eq!(v.ane_padded_bytes(DType::Fp16), Some(1024));
        assert_eq!(v.host_bo_bytes(DType::Fp16), Some(M2_PAGE_SIZE));
    }

    #[test]
    fn layernorm_rmsnorm_and_activation_lut256_parity_bounds() {
        // Verify GELU Exact, GELU Tanh, and SiLU under 256-segment ANE LUT stay within <5e-4.
        for kind in [
            ActivationKind::GeluExact,
            ActivationKind::GeluTanh,
            ActivationKind::Silu,
        ] {
            let mut max_err = 0.0f32;
            for i in -1300..=1300 {
                let x = (i as f32) * 0.01;
                let exact = eval_activation_scalar(x, kind, ActivationApprox::ExactFp32);
                let lut = eval_activation_scalar(x, kind, ActivationApprox::AneLut256);
                let err = (exact - lut).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(
                max_err < 5e-4,
                "{kind:?} LUT256 max_err={max_err} exceeds 5e-4"
            );
        }

        // Verify LayerNorm (mean=0, var~1) and RMSNorm (mean-square~1) with unit affine.
        let mut b = H14GraphBuilder::new("ln_and_rmsnorm");
        let x = b
            .input("x", TensorShape::seq_channels(1, 32, 8), DType::Fp32)
            .unwrap();
        let ln = b
            .layer_norm("ln", x, None, None, TensorAxis::C, 1e-5, false, DType::Fp32)
            .unwrap();
        let rms = b
            .layer_norm("rms", x, None, None, TensorAxis::C, 1e-5, true, DType::Fp32)
            .unwrap();
        b.mark_output(ln).unwrap();
        b.mark_output(rms).unwrap();
        let g = b.build().unwrap();

        let mut inputs = BTreeMap::new();
        inputs.insert(x, deterministic_weights_f32(55, 32 * 8, 2.0));
        let env = eval_graph(&g, &inputs, EvalPrecision::Fp32Reference).unwrap();

        let ln_out = &env[&ln];
        let rms_out = &env[&rms];
        for s in 0..8 {
            let mut sum = 0.0f32;
            let mut sq = 0.0f32;
            let mut rms_sq = 0.0f32;
            for c in 0..32 {
                let v = ln_out[c * 8 + s];
                sum += v;
                sq += v * v;
                let r = rms_out[c * 8 + s];
                rms_sq += r * r;
            }
            assert!((sum / 32.0).abs() < 1e-5);
            assert!((sq / 32.0 - 1.0).abs() < 1e-3);
            assert!((rms_sq / 32.0 - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn int8_matmul_uses_exact_i32_saturating_mac_even_when_accumulate_fp32_false() {
        // 127 * 127 = 16129 is NOT exactly representable in FP16 (rounds to 16128),
        // and summing 10 terms = 161290 overflows FP16 (65504) to +inf if rounded through FP16!
        // Exact i32 saturating MAC must produce 161290.0 exactly in FP32 output.
        let mut b = H14GraphBuilder::new("int8_mac_no_fp16_round");
        let a = b
            .input("a", TensorShape::matrix2d(1, 10), DType::Int8)
            .unwrap();
        let w = b
            .weight("w", TensorShape::matrix2d(1, 10), DType::Int8, Some(vec![127.0; 10]))
            .unwrap();
        let y = b
            .matmul("mm", a, w, None, true, 1.0, DType::Fp32)
            .unwrap();
        b.mark_output(y).unwrap();
        let mut g = b.build().unwrap();
        if let H14Op::MatMulConv1x1(ref mut m) = g.nodes[0].op {
            m.accumulate_fp32 = false;
        }
        let mut inputs = BTreeMap::new();
        inputs.insert(a, vec![127.0; 10]);

        let out = eval_graph(&g, &inputs, EvalPrecision::H14Fp16AccumFp32).unwrap();
        assert_eq!(out[&y], vec![161_290.0]);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn depthwise_conv1d_rejects_u32_overflow_kernel_size_and_dilation() {
        let mut b = H14GraphBuilder::new("dw_u32_range");
        let x = b
            .input("x", TensorShape::seq_channels(1, 4, 8), DType::Fp16)
            .unwrap();
        let w = b
            .weight("w", TensorShape::nchw(4, 1, 1, 3), DType::Fp16, None)
            .unwrap();
        let y = b
            .depthwise_conv1d("dw", x, w, None, 1, 1, 1, false, DType::Fp16)
            .unwrap();
        b.mark_output(y).unwrap();
        let mut g = b.build().unwrap();

        if let H14Op::DepthwiseConv1d(ref mut dw) = g.nodes[0].op {
            dw.dilation = (u32::MAX as usize) + 1;
        }
        assert!(matches!(
            g.validate(),
            Err(IrError::InvalidAttribute {
                op: "DepthwiseConv1d",
                ..
            })
        ));
    }

    #[test]
    fn int4_nibble_codec_and_sub_byte_alignment_are_bit_exact() {
        // Signed Int4Sym [-8..=7] round-trip with both even and odd counts.
        let sym_vals: Vec<f32> = (-8..=7).map(|v| v as f32).collect();
        let packed_sym = pack_f32_slice_to_int4_le(&sym_vals, false);
        assert_eq!(packed_sym.len(), 8);
        assert_eq!(unpack_int4_le_to_f32(&packed_sym, 16, false).unwrap(), sym_vals);

        let odd_sym = vec![-8.0, 7.0, -1.0];
        let packed_odd = pack_f32_slice_to_int4_le(&odd_sym, false);
        assert_eq!(packed_odd.len(), 2);
        assert_eq!(packed_odd[1] >> 4, 0, "unused high nibble must be zero");
        assert_eq!(unpack_int4_le_to_f32(&packed_odd, 3, false).unwrap(), odd_sym);

        // Non-zero unused high nibble on odd element count MUST be rejected.
        let mut bad_odd = packed_odd;
        bad_odd[1] |= 0x50;
        assert!(unpack_int4_le_to_f32(&bad_odd, 3, false).is_err());

        // Unsigned UInt4Asym [0..=15] round-trip.
        let asym_vals: Vec<f32> = (0..=15).map(|v| v as f32).collect();
        let packed_asym = pack_f32_slice_to_int4_le(&asym_vals, true);
        assert_eq!(packed_asym.len(), 8);
        assert_eq!(
            unpack_int4_le_to_f32(&packed_asym, 16, true).unwrap(),
            asym_vals
        );

        // Whisper-Small W_ffn_up [3072, 768, 1, 1] Int4Sym packs with 0 B padding waste (exact 4x vs FP16).
        let w_up = TensorShape::conv1x1_weight(3072, 768);
        assert_eq!(w_up.ane_padded_bytes(DType::Fp16), Some(4_718_592));
        assert_eq!(w_up.ane_padded_bytes(DType::Int4Sym), Some(1_179_648));
        // Group-major scale_zero [1, 12, 1, 3072] FP16 has 0 B row-padding waste.
        let sz = TensorShape::nchw(1, 12, 1, 3072);
        assert_eq!(sz.ane_padded_bytes(DType::Fp16), Some(73_728));
    }

    #[test]
    fn flash_attention_online_softmax_matches_fp32_across_masks_gqa_and_extreme_logits() {
        // Test MHA causal, non-causal, sliding window, chunk causal, and 4:1 GQA + ALiBi.
        let cases = [
            (2, 2, 12, 12, 16, AttentionMaskKind::None, 0u16, false),
            (2, 2, 12, 12, 16, AttentionMaskKind::Causal, 0u16, false),
            (2, 2, 1, 16, 16, AttentionMaskKind::Causal, 0u16, false), // KV-cache decode S_q=1
            (4, 4, 16, 16, 16, AttentionMaskKind::SlidingWindow, 5u16, false),
            (4, 4, 16, 16, 16, AttentionMaskKind::ChunkCausal, 4u16, false),
            (4, 1, 10, 14, 32, AttentionMaskKind::Causal, 0u16, true), // 4:1 GQA + ALiBi
        ];

        for (case_i, &(h_q, h_kv, s_q, s_kv, d, mask, win, alibi)) in cases.iter().enumerate() {
            let mut b = H14GraphBuilder::new(format!("fa_case_{case_i}"));
            let q = b
                .input("q", TensorShape::nchw(1, h_q, s_q, d), DType::Fp16)
                .unwrap();
            let k = b
                .input("k", TensorShape::nchw(1, h_kv, s_kv, d), DType::Fp16)
                .unwrap();
            let v = b
                .input("v", TensorShape::nchw(1, h_kv, s_kv, d), DType::Fp16)
                .unwrap();
            let scale = 1.0 / (d as f32).sqrt();
            let o = b
                .flash_attention("fa", q, k, v, scale, mask, win, alibi, DType::Fp16)
                .unwrap();
            b.mark_output(o).unwrap();
            let g = b.build().unwrap();

            let mut inputs = BTreeMap::new();
            inputs.insert(q, deterministic_weights_f32(0xFA01 + case_i as u64, h_q * s_q * d, 1.2));
            inputs.insert(k, deterministic_weights_f32(0xFA21 + case_i as u64, h_kv * s_kv * d, 1.2));
            inputs.insert(v, deterministic_weights_f32(0xFA41 + case_i as u64, h_kv * s_kv * d, 0.8));

            let ref_env = eval_graph(&g, &inputs, EvalPrecision::Fp32Reference).unwrap();
            let h14_env = eval_graph(&g, &inputs, EvalPrecision::H14Fp16AccumFp32).unwrap();
            let m = compare_tensors_f32(&h14_env[&o], &ref_env[&o]).unwrap();
            assert!(m.all_finite, "case {case_i} produced non-finite output");
            assert!(
                m.max_abs_err <= 2.5e-3,
                "case {case_i} max_abs_err={} > 2.5e-3",
                m.max_abs_err
            );
            assert!(
                m.cosine_similarity >= 0.9999,
                "case {case_i} cosine={} < 0.9999",
                m.cosine_similarity
            );
        }

        // Numerical stability stress test: extreme logits (~ +/- 200) must NOT overflow exp() to Inf/NaN.
        let mut b = H14GraphBuilder::new("fa_extreme_logits");
        let q = b
            .input("q", TensorShape::nchw(1, 2, 8, 16), DType::Fp16)
            .unwrap();
        let k = b
            .input("k", TensorShape::nchw(1, 2, 8, 16), DType::Fp16)
            .unwrap();
        let v = b
            .input("v", TensorShape::nchw(1, 2, 8, 16), DType::Fp16)
            .unwrap();
        let o = b
            .flash_attention(
                "fa_big",
                q,
                k,
                v,
                1.0,
                AttentionMaskKind::Causal,
                0,
                false,
                DType::Fp16,
            )
            .unwrap();
        b.mark_output(o).unwrap();
        let g = b.build().unwrap();

        let mut inputs = BTreeMap::new();
        inputs.insert(q, deterministic_weights_f32(0xE1, 2 * 8 * 16, 12.0));
        inputs.insert(k, deterministic_weights_f32(0xE2, 2 * 8 * 16, 12.0));
        inputs.insert(v, deterministic_weights_f32(0xE3, 2 * 8 * 16, 0.5));

        let ref_env = eval_graph(&g, &inputs, EvalPrecision::Fp32Reference).unwrap();
        let h14_env = eval_graph(&g, &inputs, EvalPrecision::H14Fp16AccumFp32).unwrap();
        let m = compare_tensors_f32(&h14_env[&o], &ref_env[&o]).unwrap();
        assert!(m.all_finite, "extreme logits must remain finite");
        assert!(m.max_abs_err <= 3e-3, "extreme logits max_abs={}", m.max_abs_err);
    }

    #[test]
    fn quantized_matmul_int4_matches_naive_dequantized_matmul_bit_exact() {
        for &(asym, group_enum, form, tr_rhs) in &[
            (false, QuantGroupSize::G32, MatMulForm::MatMul, true),
            (true, QuantGroupSize::G64, MatMulForm::MatMul, true),
            (false, QuantGroupSize::G64, MatMulForm::MatMul, false),
            (true, QuantGroupSize::G128, MatMulForm::Conv1x1, false),
            (false, QuantGroupSize::PerChannel, MatMulForm::Conv1x1, false),
        ] {
            let (m_dim, n_dim, k_dim) = (6usize, 48usize, 128usize);
            let g_elems = group_enum.resolve(k_dim);
            let raw_w_nk = deterministic_weights_f32(0x9001, n_dim * k_dim, 0.4);
            let (q4_nk, sz_data) =
                quantize_weight_int4_grouped(&raw_w_nk, n_dim, k_dim, g_elems, asym).unwrap();
            let dequant_nk_f16 =
                dequantize_weight_int4_grouped(&q4_nk, &sz_data, n_dim, k_dim, g_elems, asym, true)
                    .unwrap();
            let dequant_nk_f32 =
                dequantize_weight_int4_grouped(&q4_nk, &sz_data, n_dim, k_dim, g_elems, asym, false)
                    .unwrap();

            // Transpose `[N, K] -> [K, N]` when testing MatMul with transpose_rhs=false.
            let transpose_nk_to_kn = |src: &[f32]| -> Vec<f32> {
                let mut dst = vec![0.0f32; n_dim * k_dim];
                for ni in 0..n_dim {
                    for ki in 0..k_dim {
                        dst[ki * n_dim + ni] = src[ni * k_dim + ki];
                    }
                }
                dst
            };

            let q4_dtype = if asym {
                DType::UInt4Asym
            } else {
                DType::Int4Sym
            };
            let sz_shape = TensorShape::nchw(1, k_dim / g_elems, if asym { 2 } else { 1 }, n_dim);

            let (inp_shape, wt_shape, q4_store, dq_f16_store, dq_f32_store) = match form {
                MatMulForm::Conv1x1 => (
                    TensorShape::seq_channels(1, k_dim, m_dim),
                    TensorShape::conv1x1_weight(n_dim, k_dim),
                    q4_nk.clone(),
                    dequant_nk_f16.clone(),
                    dequant_nk_f32.clone(),
                ),
                MatMulForm::MatMul if tr_rhs => (
                    TensorShape::matrix2d(m_dim, k_dim),
                    TensorShape::matrix2d(n_dim, k_dim),
                    q4_nk.clone(),
                    dequant_nk_f16.clone(),
                    dequant_nk_f32.clone(),
                ),
                MatMulForm::MatMul => (
                    TensorShape::matrix2d(m_dim, k_dim),
                    TensorShape::matrix2d(k_dim, n_dim),
                    transpose_nk_to_kn(&q4_nk),
                    transpose_nk_to_kn(&dequant_nk_f16),
                    transpose_nk_to_kn(&dequant_nk_f32),
                ),
            };

            let mut qb = H14GraphBuilder::new("qmm_test");
            let qx = qb.input("x", inp_shape, DType::Fp16).unwrap();
            let qw = qb.weight("w_q4", wt_shape, q4_dtype, Some(q4_store)).unwrap();
            let qsz = qb.weight("sz", sz_shape, DType::Fp16, Some(sz_data)).unwrap();
            let qy = match form {
                MatMulForm::Conv1x1 => qb
                    .quantized_conv1x1("qmm", qx, qw, qsz, None, group_enum, 1.0, 0.75, DType::Fp16)
                    .unwrap(),
                MatMulForm::MatMul => qb
                    .quantized_matmul(
                        "qmm", qx, qw, qsz, None, group_enum, tr_rhs, 1.0, 0.75, DType::Fp16,
                    )
                    .unwrap(),
            };
            qb.mark_output(qy).unwrap();
            let qg = qb.build().unwrap();

            // Build naive dequantized MatMul/Conv1x1 reference graphs (FP16 & FP32 weights).
            let build_naive = |w_vals: Vec<f32>| -> (H14Graph, TensorId, TensorId) {
                let mut nb = H14GraphBuilder::new("naive_mm");
                let nx = nb.input("x", inp_shape, DType::Fp16).unwrap();
                let nw = nb.weight("w", wt_shape, DType::Fp16, Some(w_vals)).unwrap();
                let ny = match form {
                    MatMulForm::Conv1x1 => {
                        let out_id = nb.conv1x1("mm", nx, nw, None, DType::Fp16).unwrap();
                        if let H14Op::MatMulConv1x1(ref mut mm) = nb.nodes[0].op {
                            mm.weight_scale = 0.75;
                        }
                        out_id
                    }
                    MatMulForm::MatMul => nb
                        .matmul("mm", nx, nw, None, tr_rhs, 0.75, DType::Fp16)
                        .unwrap(),
                };
                nb.mark_output(ny).unwrap();
                (nb.build().unwrap(), nx, ny)
            };

            let (ng_f16, nx16, ny16) = build_naive(dq_f16_store);
            let (ng_f32, nx32, ny32) = build_naive(dq_f32_store);
            let x_vals = deterministic_weights_f32(0xA11C, m_dim * k_dim, 0.9);

            let mut q_in = BTreeMap::new();
            q_in.insert(qx, x_vals.clone());
            let mut n16_in = BTreeMap::new();
            n16_in.insert(nx16, x_vals.clone());
            let mut n32_in = BTreeMap::new();
            n32_in.insert(nx32, x_vals);

            // 1. Exact 0 ULP bit-exact parity in H14Fp16AccumFp32 vs naive dequantized FP16 matmul!
            let q_h14 = eval_graph(&qg, &q_in, EvalPrecision::H14Fp16AccumFp32).unwrap();
            let n_h14 = eval_graph(&ng_f16, &n16_in, EvalPrecision::H14Fp16AccumFp32).unwrap();
            let m16 = compare_tensors_f32(&q_h14[&qy], &n_h14[&ny16]).unwrap();
            assert_eq!(m16.max_abs_err, 0.0, "H14 W4A16 must match naive dequant bit-for-bit");
            assert_eq!(m16.max_f16_ulp, 0);

            // 2. Exact 0.0 parity in Fp32Reference vs naive dequantized FP32 matmul!
            let q_f32 = eval_graph(&qg, &q_in, EvalPrecision::Fp32Reference).unwrap();
            let n_f32 = eval_graph(&ng_f32, &n32_in, EvalPrecision::Fp32Reference).unwrap();
            let m32 = compare_tensors_f32(&q_f32[&qy], &n_f32[&ny32]).unwrap();
            assert_eq!(m32.max_abs_err, 0.0, "FP32 W4A16 must match naive dequant bit-for-bit");
        }
    }

    #[test]
    fn flash_attention_and_quantized_matmul_validators_reject_bad_configs() {
        // FlashAttention rejects non-multiple-of-16 d_head and causal S_q > S_kv.
        let mut b = H14GraphBuilder::new("bad_fa");
        let q = b.input("q", TensorShape::nchw(1, 2, 8, 12), DType::Fp16).unwrap();
        let k = b.input("k", TensorShape::nchw(1, 2, 8, 12), DType::Fp16).unwrap();
        let v = b.input("v", TensorShape::nchw(1, 2, 8, 12), DType::Fp16).unwrap();
        let o = b
            .flash_attention("fa", q, k, v, 0.25, AttentionMaskKind::None, 0, false, DType::Fp16)
            .unwrap();
        b.mark_output(o).unwrap();
        assert!(matches!(
            b.build(),
            Err(IrError::InvalidAttribute {
                op: "FlashAttention",
                ..
            })
        ));

        let mut b2 = H14GraphBuilder::new("bad_fa_causal");
        let q2 = b2.input("q", TensorShape::nchw(1, 2, 16, 16), DType::Fp16).unwrap();
        let k2 = b2.input("k", TensorShape::nchw(1, 2, 8, 16), DType::Fp16).unwrap();
        let v2 = b2.input("v", TensorShape::nchw(1, 2, 8, 16), DType::Fp16).unwrap();
        let o2 = b2
            .flash_attention("fa", q2, k2, v2, 0.25, AttentionMaskKind::Causal, 0, false, DType::Fp16)
            .unwrap();
        b2.mark_output(o2).unwrap();
        assert!(matches!(
            b2.build(),
            Err(IrError::InvalidAttribute {
                op: "FlashAttention",
                ..
            })
        ));

        // QuantizedMatMul rejects K not divisible by group_size and mismatched scale_zero shape.
        let mut b3 = H14GraphBuilder::new("bad_qmm");
        let x = b3.input("x", TensorShape::matrix2d(4, 48), DType::Fp16).unwrap();
        let w = b3
            .weight("w", TensorShape::matrix2d(16, 48), DType::Int4Sym, None)
            .unwrap();
        let sz = b3
            .weight("sz", TensorShape::nchw(1, 1, 1, 16), DType::Fp16, None)
            .unwrap();
        let y = b3
            .quantized_matmul(
                "qmm",
                x,
                w,
                sz,
                None,
                QuantGroupSize::G64,
                true,
                1.0,
                1.0,
                DType::Fp16,
            )
            .unwrap();
        b3.mark_output(y).unwrap();
        assert!(matches!(
            b3.build(),
            Err(IrError::InvalidAttribute {
                op: "QuantizedMatMul",
                ..
            })
        ));
    }
}
