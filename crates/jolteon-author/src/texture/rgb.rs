// Three-channel data maps use adaptive PNG filtering and a filtered DEFLATE
// stream. Keeping IDAT blocks fixed makes rebuilds reproducible.
use super::Image;
use crate::model::Result;
use zlib_rs::{compress_bound, compress_slice, DeflateConfig, ReturnCode, Strategy};

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let distance = |x: u8| (p - i32::from(x)).abs();
    [a, b, c].into_iter().min_by_key(|&x| distance(x)).unwrap()
}

pub(super) fn encode(im: &Image) -> Result<Vec<u8>> {
    let stride = im.w * 3;
    let mut previous = vec![0u8; stride];
    let mut current = previous.clone();
    let mut candidate = previous.clone();
    let mut best = previous.clone();
    let mut scanlines = Vec::with_capacity((stride + 1) * im.h);
    for row in im.bytes.chunks_exact(im.w * 4) {
        for (rgb, rgba) in current.chunks_exact_mut(3).zip(row.chunks_exact(4)) {
            rgb.copy_from_slice(&rgba[..3]);
        }
        let mut minimum = u64::MAX;
        let mut selected = 0;
        for filter in [0, 2, 1, 4] {
            let mut score = 0;
            for (i, dest) in candidate.iter_mut().enumerate() {
                let left = i.checked_sub(3).map_or(0, |j| current[j]);
                let predictor = match filter {
                    0 => 0,
                    2 => previous[i],
                    1 => left,
                    _ => paeth(
                        left,
                        previous[i],
                        i.checked_sub(3).map_or(0, |j| previous[j]),
                    ),
                };
                *dest = current[i].wrapping_sub(predictor);
                score += u64::from((*dest as i8).unsigned_abs());
            }
            if score < minimum {
                minimum = score;
                selected = filter;
                std::mem::swap(&mut best, &mut candidate);
                if minimum == 0 {
                    break;
                }
            }
        }
        scanlines.push(selected);
        scanlines.extend_from_slice(&best);
        std::mem::swap(&mut current, &mut previous);
    }
    let mut storage = vec![0; compress_bound(scanlines.len())];
    let config = DeflateConfig {
        level: 6,
        mem_level: 9,
        strategy: Strategy::Filtered,
        ..Default::default()
    };
    let (compressed, status) = compress_slice(&mut storage, &scanlines, config);
    if status != ReturnCode::Ok {
        return Err(format!("RGB map compression failed: {status:?}"));
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, im.w as u32, im.h as u32);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    for chunk in compressed.chunks(65536) {
        writer
            .write_chunk(png::chunk::IDAT, chunk)
            .map_err(|e| e.to_string())?;
    }
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}
