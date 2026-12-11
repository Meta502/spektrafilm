//! RGB transfer functions used by the supported colour spaces.

use crate::color::Vec3;

#[inline]
fn signed_pow(v: f64, p: f64) -> f64 {
    if v < 0.0 {
        -((-v).powf(p))
    } else {
        v.powf(p)
    }
}

fn srgb_decode(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        signed_pow((v + 0.055) / 1.055, 2.4)
    }
}

fn srgb_encode(v: f64) -> f64 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * signed_pow(v, 1.0 / 2.4) - 0.055
    }
}

fn romm_decode(v: f64) -> f64 {
    let e_t = 16.0_f64.powf(1.8 / (1.0 - 1.8));
    if v < e_t {
        v / 16.0
    } else {
        signed_pow(v, 1.8)
    }
}

fn romm_encode(v: f64) -> f64 {
    let e_t = 16.0_f64.powf(1.8 / (1.0 - 1.8));
    if v < e_t {
        v * 16.0
    } else {
        signed_pow(v, 1.0 / 1.8)
    }
}

fn bt709_decode(v: f64) -> f64 {
    if v < 0.081 {
        v / 4.5
    } else {
        signed_pow((v + 0.099) / 1.099, 1.0 / 0.45)
    }
}

fn bt709_encode(v: f64) -> f64 {
    if v < 0.018 {
        4.5 * v
    } else {
        1.099 * signed_pow(v, 0.45) - 0.099
    }
}

fn bt2020_decode(v: f64) -> f64 {
    if v < 0.08145 {
        v / 4.5
    } else {
        signed_pow((v + 0.0993 - 1.0) / 1.0993, 1.0 / 0.45)
    }
}

fn bt2020_encode(v: f64) -> f64 {
    if v < 0.0181 {
        4.5 * v
    } else {
        1.0993 * signed_pow(v, 0.45) - 0.0993
    }
}

fn smpte240m_decode(v: f64) -> f64 {
    if v < 0.1115 {
        v / 4.0
    } else {
        signed_pow((v + 0.1115) / 1.1115, 1.0 / 0.45)
    }
}

fn smpte240m_encode(v: f64) -> f64 {
    if v < 0.0228 {
        4.0 * v
    } else {
        1.1115 * signed_pow(v, 0.45) - 0.1115
    }
}

fn rimm_decode(v: f64) -> f64 {
    let e_clip = 2.0;
    let v_clip = 1.099 * signed_pow(e_clip, 0.45) - 0.099;
    let m = v_clip * v;
    if v < 0.018 * 4.5 {
        m / 4.5
    } else {
        signed_pow((m + 0.099) / 1.099, 1.0 / 0.45)
    }
}

fn rimm_encode(v: f64) -> f64 {
    let e_clip = 2.0;
    let v_clip = 1.099 * signed_pow(e_clip, 0.45) - 0.099;
    let q = 1.0 / v_clip;
    if v < 0.018 {
        q * 4.5 * v
    } else if v > e_clip {
        q * 1.0
    } else {
        q * (1.099 * signed_pow(v, 0.45) - 0.099)
    }
}

fn vlog_decode(v: f64) -> f64 {
    let (cut1, cut2, b, c, d) = (0.01, 0.181, 0.00873, 0.241514, 0.598206);
    let _ = cut1;
    if v < cut2 {
        (v - 0.125) / 5.6
    } else {
        10.0_f64.powf((v - d) / c) - b
    }
}

fn vlog_encode(v: f64) -> f64 {
    let (cut1, b, c, d) = (0.01, 0.00873, 0.241514, 0.598206);
    if v < cut1 {
        5.6 * v + 0.125
    } else {
        c * (v + b).log10() + d
    }
}

fn slog3_decode(v: f64) -> f64 {
    // Sony S-Log3 (10-bit normalised code value, reflection scale).
    let cut = 0.01125;
    let a = 0.410557;
    let b = 0.055669;
    let c = 0.086357;
    let d = 0.033348;
    let e = 0.010166;
    if v < cut {
        (v - 0.125) / 5.6
    } else {
        let x = (v - b) / a;
        let y = 10.0_f64.powf(x * c + d);
        y - e
    }
}

fn slog3_encode(v: f64) -> f64 {
    let cut = 0.01125;
    let a = 0.410557;
    let b = 0.055669;
    let c = 0.086357;
    let d = 0.033348;
    let e = 0.010166;
    if v < cut {
        5.6 * v + 0.125
    } else {
        a * ((v + e).log10() - d) / c + b
    }
}

fn apply_decode(v: f64, name: Option<&str>) -> f64 {
    match name {
        Some("eotf_sRGB") => srgb_decode(v),
        Some("cctf_decoding_ROMMRGB") => romm_decode(v),
        Some("oetf_inverse_BT709") => bt709_decode(v),
        Some("oetf_inverse_BT2020") => bt2020_decode(v),
        Some("oetf_inverse_SMPTE240M") => smpte240m_decode(v),
        Some("cctf_decoding_RIMMRGB") => rimm_decode(v),
        Some("log_decoding_VLog") => vlog_decode(v),
        Some("log_decoding_SLog3") | Some("log_decoding_SLog3_Cine") => slog3_decode(v),
        _ => v,
    }
}

fn apply_encode(v: f64, name: Option<&str>) -> f64 {
    match name {
        Some("eotf_inverse_sRGB") => srgb_encode(v),
        Some("cctf_encoding_ROMMRGB") => romm_encode(v),
        Some("oetf_BT709") => bt709_encode(v),
        Some("oetf_BT2020") => bt2020_encode(v),
        Some("oetf_SMPTE240M") => smpte240m_encode(v),
        Some("cctf_encoding_RIMMRGB") => rimm_encode(v),
        Some("log_encoding_VLog") => vlog_encode(v),
        Some("log_encoding_SLog3") | Some("log_encoding_SLog3_Cine") => slog3_encode(v),
        _ => v,
    }
}

pub fn decode_rgb(rgb: Vec3, cctf: Option<&str>) -> Vec3 {
    [
        apply_decode(rgb[0], cctf),
        apply_decode(rgb[1], cctf),
        apply_decode(rgb[2], cctf),
    ]
}

pub fn encode_rgb(rgb: Vec3, cctf: Option<&str>) -> Vec3 {
    [
        apply_encode(rgb[0], cctf),
        apply_encode(rgb[1], cctf),
        apply_encode(rgb[2], cctf),
    ]
}

pub fn decode_scalar(v: f64, cctf: Option<&str>) -> f64 {
    apply_decode(v, cctf)
}

pub fn encode_scalar(v: f64, cctf: Option<&str>) -> f64 {
    apply_encode(v, cctf)
}
