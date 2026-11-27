//! CPU-only pixel decoders and summaries used by opt-in frame graph readbacks.

use ash::vk;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProbeSummary {
    pub sampled: u64,
    pub nonzero: u64,
    pub max_rgb: [u8; 3],
    pub sum_rgb: [u64; 3],
}

pub fn bytes_per_pixel(format: vk::Format) -> Option<usize> {
    match format {
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32 => Some(4),
        vk::Format::R16G16B16A16_SFLOAT => Some(8),
        _ => None,
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let fraction = (bits & 0x03ff) as u32;
    let out = match exponent {
        0 if fraction == 0 => sign,
        0 => {
            let mut mantissa = fraction;
            let mut exp = 113u32;
            while (mantissa & 0x400) == 0 {
                mantissa <<= 1;
                exp -= 1;
            }
            sign | (exp << 23) | ((mantissa & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (fraction << 13),
        _ => sign | ((exponent + 112) << 23) | (fraction << 13),
    };
    f32::from_bits(out)
}

fn unsigned_float(bits: u32, mantissa_bits: u32) -> f32 {
    let mantissa_mask = (1u32 << mantissa_bits) - 1;
    let exponent = (bits >> mantissa_bits) & 0x1f;
    let mantissa = bits & mantissa_mask;
    if exponent == 0 {
        (mantissa as f32) * 2.0f32.powi(1 - 15 - mantissa_bits as i32)
    } else if exponent == 31 {
        if mantissa == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + (mantissa as f32) / (1u32 << mantissa_bits) as f32)
            * 2.0f32.powi(exponent as i32 - 15)
    }
}

fn to_u8(value: f32) -> u8 {
    if value.is_finite() {
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
    } else if value.is_sign_positive() {
        255
    } else {
        0
    }
}

pub fn decode_rgb8(format: vk::Format, bytes: &[u8]) -> Option<[u8; 3]> {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB if bytes.len() >= 4 => {
            Some([bytes[0], bytes[1], bytes[2]])
        }
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB if bytes.len() >= 4 => {
            Some([bytes[2], bytes[1], bytes[0]])
        }
        vk::Format::R16G16B16A16_SFLOAT if bytes.len() >= 8 => Some([
            to_u8(half_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))),
            to_u8(half_to_f32(u16::from_le_bytes([bytes[2], bytes[3]]))),
            to_u8(half_to_f32(u16::from_le_bytes([bytes[4], bytes[5]]))),
        ]),
        vk::Format::B10G11R11_UFLOAT_PACK32 if bytes.len() >= 4 => {
            let value = u32::from_le_bytes(bytes[..4].try_into().ok()?);
            let r = unsigned_float(value & 0x7ff, 6);
            let g = unsigned_float((value >> 11) & 0x7ff, 6);
            let b = unsigned_float((value >> 22) & 0x3ff, 5);
            Some([to_u8(r), to_u8(g), to_u8(b)])
        }
        vk::Format::A2B10G10R10_UNORM_PACK32 if bytes.len() >= 4 => {
            let value = u32::from_le_bytes(bytes[..4].try_into().ok()?);
            Some([
                (((value & 0x3ff) * 255 + 511) / 1023) as u8,
                ((((value >> 10) & 0x3ff) * 255 + 511) / 1023) as u8,
                ((((value >> 20) & 0x3ff) * 255 + 511) / 1023) as u8,
            ])
        }
        _ => None,
    }
}

pub fn summarize(format: vk::Format, data: &[u8]) -> Option<ProbeSummary> {
    let bpp = bytes_per_pixel(format)?;
    let mut out = ProbeSummary::default();
    for pixel in data.chunks_exact(bpp) {
        let rgb = decode_rgb8(format, pixel)?;
        out.sampled += 1;
        if rgb != [0; 3] {
            out.nonzero += 1;
        }
        for i in 0..3 {
            out.max_rgb[i] = out.max_rgb[i].max(rgb[i]);
            out.sum_rgb[i] += u64::from(rgb[i]);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_rgba8_channels() {
        assert_eq!(
            decode_rgb8(vk::Format::R8G8B8A8_UNORM, &[7, 80, 200, 255]),
            Some([7, 80, 200])
        );
    }

    #[test]
    fn decodes_fp16_one_and_half() {
        assert_eq!(
            decode_rgb8(
                vk::Format::R16G16B16A16_SFLOAT,
                &[0x00, 0x3c, 0x00, 0x38, 0x00, 0x00, 0x00, 0x3c]
            ),
            Some([255, 128, 0])
        );
    }

    #[test]
    fn decodes_r11g11b10_unsigned_float() {
        let packed = 15u32 << 6 | (15u32 << 17) | (15u32 << 27); // 1.0 in each channel
        assert_eq!(
            decode_rgb8(vk::Format::B10G11R11_UFLOAT_PACK32, &packed.to_le_bytes()),
            Some([255; 3])
        );
    }

    #[test]
    fn decodes_r10g10b10a2_unorm() {
        let packed = 1023u32 | (512u32 << 10) | (0u32 << 20) | (3u32 << 30);
        assert_eq!(
            decode_rgb8(vk::Format::A2B10G10R10_UNORM_PACK32, &packed.to_le_bytes()),
            Some([255, 128, 0])
        );
    }
}
