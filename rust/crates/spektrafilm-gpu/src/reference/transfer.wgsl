// Shared core RGB transfer functions mimicking color/transfer.rs.
// IDs 0..8 mean none, sRGB, ROMM, BT.709, BT.2020, 240M, RIMM, V-Log, S-Log3.

fn signed_power(value: f32, power: f32) -> f32 {
    if (value < 0.0) {
        return -pow(-value, power);
    }
    return pow(value, power);
}

fn decode_component(value: f32, id: u32) -> f32 {
    if (id == 1u) {
        if (value <= 0.04045) { return value / 12.92; }
        return signed_power((value + 0.055) / 1.055, 2.4);
    }
    if (id == 2u) {
        let e_t = pow(16.0, 1.8 / (1.0 - 1.8));
        if (value < e_t) { return value / 16.0; }
        return signed_power(value, 1.8);
    }
    if (id == 3u) {
        if (value < 0.081) { return value / 4.5; }
        return signed_power((value + 0.099) / 1.099, 1.0 / 0.45);
    }
    if (id == 4u) {
        if (value < 0.08145) { return value / 4.5; }
        return signed_power((value + 0.0993 - 1.0) / 1.0993, 1.0 / 0.45);
    }
    if (id == 5u) {
        if (value < 0.1115) { return value / 4.0; }
        return signed_power((value + 0.1115) / 1.1115, 1.0 / 0.45);
    }
    if (id == 6u) {
        let v_clip = 1.099 * signed_power(2.0, 0.45) - 0.099;
        let m = v_clip * value;
        if (value < 0.018 * 4.5) { return m / 4.5; }
        return signed_power((m + 0.099) / 1.099, 1.0 / 0.45);
    }
    if (id == 7u) {
        if (value < 0.181) { return (value - 0.125) / 5.6; }
        return pow(10.0, (value - 0.598206) / 0.241514) - 0.00873;
    }
    if (id == 8u) {
        if (value < 0.01125) { return (value - 0.125) / 5.6; }
        return pow(10.0, (value - 0.055669) / 0.410557 * 0.086357 + 0.033348) - 0.010166;
    }
    return value;
}

fn encode_component(value: f32, id: u32) -> f32 {
    if (id == 1u) {
        if (value <= 0.0031308) { return value * 12.92; }
        return 1.055 * signed_power(value, 1.0 / 2.4) - 0.055;
    }
    if (id == 2u) {
        let e_t = pow(16.0, 1.8 / (1.0 - 1.8));
        if (value < e_t) { return value * 16.0; }
        return signed_power(value, 1.0 / 1.8);
    }
    if (id == 3u) {
        if (value < 0.018) { return 4.5 * value; }
        return 1.099 * signed_power(value, 0.45) - 0.099;
    }
    if (id == 4u) {
        if (value < 0.0181) { return 4.5 * value; }
        return 1.0993 * signed_power(value, 0.45) - 0.0993;
    }
    if (id == 5u) {
        if (value < 0.0228) { return 4.0 * value; }
        return 1.1115 * signed_power(value, 0.45) - 0.1115;
    }
    if (id == 6u) {
        let e_clip = 2.0;
        let v_clip = 1.099 * signed_power(e_clip, 0.45) - 0.099;
        let q = 1.0 / v_clip;
        if (value < 0.018) { return q * 4.5 * value; }
        if (value > e_clip) { return q; }
        return q * (1.099 * signed_power(value, 0.45) - 0.099);
    }
    if (id == 7u) {
        if (value < 0.01) { return 5.6 * value + 0.125; }
        return 0.241514 * log(value + 0.00873) / 2.302585092994046 + 0.598206;
    }
    if (id == 8u) {
        if (value < 0.01125) { return 5.6 * value + 0.125; }
        return 0.410557 * (log(value + 0.010166) / 2.302585092994046 - 0.033348)
            / 0.086357 + 0.055669;
    }
    return value;
}
