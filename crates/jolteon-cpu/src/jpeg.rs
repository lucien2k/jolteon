//! Zero-dependency pure-Rust Baseline Sequential JPEG Decoder (`SOF0`/`SOF1`, ITU-T T.81).
//! Supports 1-channel grayscale & 3-channel YCbCr (4:4:4, 4:2:2, 4:2:0, 4:4:0), DQT 8/16-bit,
//! DHT with 8-bit fast lookup table, DRI/RST restart intervals, and separable 8×8 IDCT.

const ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone)]
struct JpegHuff {
    /// 8-bit fast lookup: `(len << 8) | sym` (`0` = miss -> use canonical 9..16 loop).
    fast: [u16; 256],
    max_code: [i32; 17],
    val_offset: [i32; 17],
    symbols: Vec<u8>,
}

impl Default for JpegHuff {
    fn default() -> Self {
        Self { fast: [0; 256], max_code: [-1; 17], val_offset: [0; 17], symbols: Vec::new() }
    }
}

impl JpegHuff {
    fn build(counts: &[u8; 16], symbols: Vec<u8>) -> Self {
        let mut h = Self { fast: [0; 256], max_code: [-1; 17], val_offset: [0; 17], symbols };
        let mut code: i32 = 0;
        let mut idx: i32 = 0;
        for bits in 1..=16usize {
            let cnt = counts[bits - 1] as i32;
            if cnt > 0 {
                h.val_offset[bits] = idx - code;
                h.max_code[bits] = code + cnt - 1;
                if bits <= 8 {
                    let shift = 8 - bits;
                    for k in 0..cnt {
                        let sym = h.symbols[(idx + k) as usize] as u16;
                        let entry = ((bits as u16) << 8) | sym;
                        let base = ((code + k) as usize) << shift;
                        for j in 0..(1usize << shift) {
                            h.fast[base + j] = entry;
                        }
                    }
                }
                idx += cnt;
                code += cnt;
            }
            code <<= 1;
        }
        h
    }
}

#[derive(Clone, Copy, Default)]
struct Component {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_idx: usize,
    dc_tbl: usize,
    ac_tbl: usize,
    dc_pred: i32,
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    marker_hit: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, buf: 0, bits: 0, marker_hit: 0 }
    }

    #[inline(always)]
    fn fill(&mut self) {
        while self.bits <= 56 {
            if self.pos >= self.data.len() || self.marker_hit != 0 {
                // Pad with 1-bits on EOF/marker so Huffman decode terminates gracefully
                self.buf = (self.buf << 8) | 0xFF;
                self.bits += 8;
                continue;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                // Skip fill 0xFF bytes
                let mut next = if self.pos < self.data.len() { self.data[self.pos] } else { 0xD9 };
                while next == 0xFF && self.pos + 1 < self.data.len() {
                    self.pos += 1;
                    next = self.data[self.pos];
                }
                if next == 0x00 {
                    // Byte-stuffed literal 0xFF
                    self.pos += 1;
                    self.buf = (self.buf << 8) | 0xFF;
                    self.bits += 8;
                } else {
                    self.marker_hit = next;
                    if self.pos < self.data.len() { self.pos += 1; }
                    self.buf = (self.buf << 8) | 0xFF;
                    self.bits += 8;
                }
            } else {
                self.buf = (self.buf << 8) | (b as u64);
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    fn peek_bits(&mut self, n: u32) -> u32 {
        if self.bits < n { self.fill(); }
        ((self.buf >> (self.bits - n)) & ((1u64 << n) - 1)) as u32
    }

    #[inline(always)]
    fn drop_bits(&mut self, n: u32) {
        self.bits = self.bits.saturating_sub(n);
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> i32 {
        if n == 0 { return 0; }
        let v = self.peek_bits(n) as i32;
        self.drop_bits(n);
        v
    }

    #[inline(always)]
    fn decode_huff(&mut self, tbl: &JpegHuff) -> Result<u8, String> {
        if self.bits < 16 { self.fill(); }
        let top8 = ((self.buf >> (self.bits - 8)) & 0xFF) as usize;
        let fast = tbl.fast[top8];
        if fast != 0 {
            self.bits -= (fast >> 8) as u32;
            return Ok((fast & 0xFF) as u8);
        }
        let mut code: i32 = 0;
        for len in 1..=16usize {
            code = (code << 1) | self.read_bits(1);
            if code <= tbl.max_code[len] {
                let idx = (code + tbl.val_offset[len]) as usize;
                return tbl.symbols.get(idx).copied().ok_or_else(|| "jpeg: huffman index OOB".into());
            }
        }
        Err("jpeg: invalid huffman code".into())
    }

    #[inline(always)]
    fn receive_extend(&mut self, n: u32) -> i32 {
        if n == 0 { return 0; }
        let v = self.read_bits(n);
        let threshold = 1i32 << (n - 1);
        if v < threshold { v - ((1i32 << n) - 1) } else { v }
    }

    fn consume_restart(&mut self) {
        self.buf = 0;
        self.bits = 0;
        if self.marker_hit >= 0xD0 && self.marker_hit <= 0xD7 {
            self.marker_hit = 0;
            return;
        }
        self.marker_hit = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF && self.data[self.pos + 1] != 0x00 && self.data[self.pos + 1] != 0xFF {
                let m = self.data[self.pos + 1];
                if (0xD0..=0xD7).contains(&m) {
                    self.pos += 2;
                    return;
                }
                break;
            }
            self.pos += 1;
        }
    }
}

/// Fast separable 8×8 inverse DCT (AAN / Loeffler scaled floating-point, exact ITU-T T.81).
#[inline]
fn idct_8x8(coeffs: &[f32; 64], out: &mut [u8; 64]) {
    // Precomputed `cos((2*x + 1) * u * pi / 16) * alpha(u) * 0.5`
    const C: [[f32; 8]; 8] = [
        [ 0.35355339,  0.49039264,  0.46193977,  0.41573481,  0.35355339,  0.27778512,  0.19134172,  0.09754516],
        [ 0.35355339,  0.41573481,  0.19134172, -0.09754516, -0.35355339, -0.49039264, -0.46193977, -0.27778512],
        [ 0.35355339,  0.27778512, -0.19134172, -0.49039264, -0.35355339,  0.09754516,  0.46193977,  0.41573481],
        [ 0.35355339,  0.09754516, -0.46193977, -0.27778512,  0.35355339,  0.41573481, -0.19134172, -0.49039264],
        [ 0.35355339, -0.09754516, -0.46193977,  0.27778512,  0.35355339, -0.41573481, -0.19134172,  0.49039264],
        [ 0.35355339, -0.27778512, -0.19134172,  0.49039264, -0.35355339, -0.09754516,  0.46193977, -0.41573481],
        [ 0.35355339, -0.41573481,  0.19134172,  0.09754516, -0.35355339,  0.49039264, -0.46193977,  0.27778512],
        [ 0.35355339, -0.49039264,  0.46193977, -0.41573481,  0.35355339, -0.27778512,  0.19134172, -0.09754516],
    ];

    let mut tmp = [0.0f32; 64];
    // 1D IDCT along rows
    for r in 0..8 {
        let row = &coeffs[r * 8..r * 8 + 8];
        // Fast DC-only row shortcut
        if row[1] == 0.0 && row[2] == 0.0 && row[3] == 0.0
            && row[4] == 0.0 && row[5] == 0.0 && row[6] == 0.0 && row[7] == 0.0
        {
            let v = row[0] * 0.35355339;
            for x in 0..8 { tmp[r * 8 + x] = v; }
        } else {
            for x in 0..8 {
                let cx = &C[x];
                tmp[r * 8 + x] = row[0] * cx[0] + row[1] * cx[1] + row[2] * cx[2] + row[3] * cx[3]
                    + row[4] * cx[4] + row[5] * cx[5] + row[6] * cx[6] + row[7] * cx[7];
            }
        }
    }
    // 1D IDCT along columns + +128 level shift + clamp [0, 255]
    for x in 0..8 {
        for y in 0..8 {
            let cy = &C[y];
            let sum = tmp[x] * cy[0] + tmp[8 + x] * cy[1] + tmp[16 + x] * cy[2] + tmp[24 + x] * cy[3]
                + tmp[32 + x] * cy[4] + tmp[40 + x] * cy[5] + tmp[48 + x] * cy[6] + tmp[56 + x] * cy[7];
            out[y * 8 + x] = (sum + 128.5).clamp(0.0, 255.0) as u8;
        }
    }
}

/// Decode a baseline sequential JPEG byte slice into `(width, height, rgba8)`.
pub fn decode_jpeg_rgba(data: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err("jpeg: invalid SOI signature".into());
    }

    let mut qtables = [[1.0f32; 64]; 4];
    let mut dc_huff: [JpegHuff; 4] = Default::default();
    let mut ac_huff: [JpegHuff; 4] = Default::default();
    let mut comps = [Component::default(); 4];
    let mut num_comps = 0usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut restart_interval = 0usize;

    let mut pos = 2usize;
    let mut scan_start = None;

    while pos + 1 < data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < data.len() && data[pos] == 0xFF { pos += 1; }
        if pos >= data.len() { break; }
        let marker = data[pos];
        pos += 1;

        if marker == 0xD9 { break; } // EOI
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) { continue; }

        if pos + 2 > data.len() { return Err("jpeg: truncated marker length".into()); }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err("jpeg: invalid segment length".into());
        }
        let seg = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut o = 0usize;
                while o < seg.len() {
                    let pq_tq = seg[o];
                    o += 1;
                    let prec = (pq_tq >> 4) as usize;
                    let tq = (pq_tq & 0x0F) as usize;
                    if tq >= 4 { return Err("jpeg: invalid DQT id".into()); }
                    if prec == 0 {
                        if o + 64 > seg.len() { return Err("jpeg: truncated DQT".into()); }
                        for i in 0..64 { qtables[tq][ZIGZAG[i]] = seg[o + i] as f32; }
                        o += 64;
                    } else {
                        if o + 128 > seg.len() { return Err("jpeg: truncated 16-bit DQT".into()); }
                        for i in 0..64 {
                            qtables[tq][ZIGZAG[i]] = u16::from_be_bytes([seg[o + i * 2], seg[o + i * 2 + 1]]) as f32;
                        }
                        o += 128;
                    }
                }
            }
            0xC4 => {
                // DHT
                let mut o = 0usize;
                while o < seg.len() {
                    if o + 17 > seg.len() { return Err("jpeg: truncated DHT".into()); }
                    let tc_th = seg[o];
                    let tc = (tc_th >> 4) as usize;
                    let th = (tc_th & 0x0F) as usize;
                    if th >= 4 { return Err("jpeg: invalid DHT id".into()); }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[o + 1..o + 17]);
                    o += 17;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if o + total > seg.len() { return Err("jpeg: truncated DHT symbols".into()); }
                    let syms = seg[o..o + total].to_vec();
                    o += total;
                    let tbl = JpegHuff::build(&counts, syms);
                    if tc == 0 { dc_huff[th] = tbl; } else { ac_huff[th] = tbl; }
                }
            }
            0xDD => {
                // DRI
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xC0 | 0xC1 => {
                // SOF0 / SOF1 baseline / extended sequential DCT
                if seg.len() < 6 { return Err("jpeg: truncated SOF".into()); }
                let prec = seg[0];
                if prec != 8 { return Err(format!("jpeg: unsupported precision {prec}")); }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                num_comps = seg[5] as usize;
                if num_comps == 0 || num_comps > 4 || seg.len() < 6 + num_comps * 3 {
                    return Err("jpeg: invalid SOF components".into());
                }
                for c in 0..num_comps {
                    let b = 6 + c * 3;
                    comps[c] = Component {
                        id: seg[b],
                        h_samp: ((seg[b + 1] >> 4) as usize).max(1),
                        v_samp: ((seg[b + 1] & 0x0F) as usize).max(1),
                        qt_idx: (seg[b + 2] as usize).min(3),
                        dc_tbl: 0,
                        ac_tbl: 0,
                        dc_pred: 0,
                    };
                }
            }
            0xC2 => return Err("jpeg: progressive SOF2 not supported in Tier 1".into()),
            0xDA => {
                // SOS
                if seg.len() < 1 { return Err("jpeg: truncated SOS".into()); }
                let ns = seg[0] as usize;
                if seg.len() < 1 + ns * 2 + 3 { return Err("jpeg: invalid SOS".into()); }
                for s in 0..ns {
                    let cid = seg[1 + s * 2];
                    let td_ta = seg[2 + s * 2];
                    for c in 0..num_comps {
                        if comps[c].id == cid {
                            comps[c].dc_tbl = ((td_ta >> 4) as usize).min(3);
                            comps[c].ac_tbl = ((td_ta & 0x0F) as usize).min(3);
                        }
                    }
                }
                scan_start = Some(pos);
                break;
            }
            _ => {}
        }
    }

    let scan_pos = scan_start.ok_or("jpeg: missing SOS scan")?;
    if width == 0 || height == 0 || num_comps == 0 {
        return Err("jpeg: missing SOF header".into());
    }

    let h_max = comps[..num_comps].iter().map(|c| c.h_samp).max().unwrap_or(1);
    let v_max = comps[..num_comps].iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcu_w = h_max * 8;
    let mcu_h = v_max * 8;
    let mcus_x = (width + mcu_w - 1) / mcu_w;
    let mcus_y = (height + mcu_h - 1) / mcu_h;

    let mut rgba = vec![255u8; width * height * 4];
    let mut br = JpegBitReader::new(data, scan_pos);
    let mut mcu_blocks = vec![vec![0u8; 64 * h_max * v_max]; num_comps];
    let mut mcu_done = 0usize;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if restart_interval > 0 && mcu_done > 0 && mcu_done % restart_interval == 0 {
                br.consume_restart();
                for c in 0..num_comps { comps[c].dc_pred = 0; }
            }

            // Decode all 8×8 blocks in this MCU
            for c in 0..num_comps {
                let comp = &mut comps[c];
                let qt = &qtables[comp.qt_idx];
                let dc_t = &dc_huff[comp.dc_tbl];
                let ac_t = &ac_huff[comp.ac_tbl];
                let hs = comp.h_samp;
                let vs = comp.v_samp;
                let cw = hs * 8;

                for by in 0..vs {
                    for bx in 0..hs {
                        let mut coeffs = [0.0f32; 64];
                        let s_dc = br.decode_huff(dc_t)?;
                        let diff = br.receive_extend(s_dc as u32);
                        comp.dc_pred += diff;
                        coeffs[0] = (comp.dc_pred as f32) * qt[0];

                        let mut k = 1usize;
                        while k < 64 {
                            let rs = br.decode_huff(ac_t)?;
                            if rs == 0x00 { break; } // EOB
                            let run = (rs >> 4) as usize;
                            let size = (rs & 0x0F) as u32;
                            if rs == 0xF0 {
                                k += 16;
                                continue;
                            }
                            k += run;
                            if k >= 64 { break; }
                            let val = br.receive_extend(size);
                            let zz = ZIGZAG[k];
                            coeffs[zz] = (val as f32) * qt[zz];
                            k += 1;
                        }

                        let mut blk = [0u8; 64];
                        idct_8x8(&coeffs, &mut blk);
                        let dst = &mut mcu_blocks[c];
                        for py in 0..8 {
                            let dst_row = (by * 8 + py) * cw + bx * 8;
                            dst[dst_row..dst_row + 8].copy_from_slice(&blk[py * 8..py * 8 + 8]);
                        }
                    }
                }
            }

            // Write MCU pixels with upsampling & BT.601 YCbCr -> RGB conversion
            let base_x = mx * mcu_w;
            let base_y = my * mcu_h;
            let x_end = (base_x + mcu_w).min(width);
            let y_end = (base_y + mcu_h).min(height);

            if num_comps == 1 {
                let cw = comps[0].h_samp * 8;
                for py in base_y..y_end {
                    let ly = py - base_y;
                    for px in base_x..x_end {
                        let lx = px - base_x;
                        let g = mcu_blocks[0][ly * cw + lx];
                        let o = (py * width + px) * 4;
                        rgba[o] = g;
                        rgba[o + 1] = g;
                        rgba[o + 2] = g;
                    }
                }
            } else {
                let (hs0, vs0) = (comps[0].h_samp, comps[0].v_samp);
                let (hs1, vs1) = (comps[1].h_samp, comps[1].v_samp);
                let (hs2, vs2) = (comps[2].h_samp, comps[2].v_samp);
                let (cw0, cw1, cw2) = (hs0 * 8, hs1 * 8, hs2 * 8);
                for py in base_y..y_end {
                    let ly = py - base_y;
                    let y0 = (ly * vs0) / v_max;
                    let y1 = (ly * vs1) / v_max;
                    let y2 = (ly * vs2) / v_max;
                    for px in base_x..x_end {
                        let lx = px - base_x;
                        let x0 = (lx * hs0) / h_max;
                        let x1 = (lx * hs1) / h_max;
                        let x2 = (lx * hs2) / h_max;
                        let yv = mcu_blocks[0][y0 * cw0 + x0] as f32;
                        let cb = mcu_blocks[1][y1 * cw1 + x1] as f32 - 128.0;
                        let cr = mcu_blocks[2][y2 * cw2 + x2] as f32 - 128.0;
                        let r = (yv + 1.402 * cr + 0.5).clamp(0.0, 255.0) as u8;
                        let g = (yv - 0.344136 * cb - 0.714136 * cr + 0.5).clamp(0.0, 255.0) as u8;
                        let b = (yv + 1.772 * cb + 0.5).clamp(0.0, 255.0) as u8;
                        let o = (py * width + px) * 4;
                        rgba[o] = r;
                        rgba[o + 1] = g;
                        rgba[o + 2] = b;
                    }
                }
            }
            mcu_done += 1;
        }
    }

    Ok((width as u32, height as u32, rgba))
}
