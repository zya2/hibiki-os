// Host-side check: decode an MP3 with our decoder and compare against
// a reference f32le stereo raw file (ffmpeg). Usage:
//   cargo run --example mp3check -- file.mp3 file.ref.raw
use oto_os::mp3::Mp3Decoder;
use oto_os::source::SliceSource;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mp3 = std::fs::read(&args[1]).unwrap();
    let raw = std::fs::read(&args[2]).unwrap();
    let reference: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut dec = Box::new(Mp3Decoder::new());
    let mut src = SliceSource::new(&mp3);
    dec.open(&mut src).unwrap();
    println!(
        "rate={} ch={} bitrate={} vbr={} duration={:.3}s est={} title={:?} artist={:?}",
        dec.sample_rate(), dec.channels(), dec.bitrate_kbps, dec.vbr,
        dec.duration_seconds(), dec.duration_is_estimate(),
        dec.tags.title_str(), dec.tags.artist_str()
    );
    let mut out: Vec<f32> = Vec::new();
    let mut buf = [0f32; 4096];
    loop {
        let n = dec.decode(&mut src, &mut buf);
        if n == 0 { break; }
        out.extend_from_slice(&buf[..n * 2]);
    }
    let frames = out.len() / 2;
    let ref_frames = reference.len() / 2;
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let peak = out.iter().fold(0f32, |a, &x| a.max(x.abs()));
    // best-lag correlation on left channel
    let mut best = (0f32, 0i32);
    for lag in -3000i32..=3000 {
        let mut dot = 0f64; let mut a = 0f64; let mut b = 0f64; let mut cnt = 0usize;
        let start = 4096usize;
        let end = frames.min(ref_frames).saturating_sub(4096);
        if end <= start { break; }
        for i in (start..end).step_by(3) {
            let j = i as i32 + lag;
            if j < 0 || j as usize >= ref_frames { continue; }
            let x = out[i * 2] as f64;
            let y = reference[j as usize * 2] as f64;
            dot += x * y; a += x * x; b += y * y; cnt += 1;
        }
        if cnt > 100 && a > 0.0 && b > 0.0 {
            let corr = (dot / (a.sqrt() * b.sqrt())) as f32;
            if corr > best.0 { best = (corr, lag); }
        }
    }
    println!(
        "frames={} ref_frames={} rms={:.5} ref_rms={:.5} peak={:.4} corr={:.6} lag={}",
        frames, ref_frames, rms(&out), rms(&reference), peak, best.0, best.1
    );
}
