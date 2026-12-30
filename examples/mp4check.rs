//! Host-side MP4 demuxer check: parse a file and walk both sample
//! tables. Usage: cargo run --example mp4check --target
//! x86_64-unknown-linux-gnu -- file.mp4
use oto_os::mp4::{Mp4, SampleCursor};
use oto_os::source::SliceSource;

fn main() {
    let path = std::env::args().nth(1).expect("usage: mp4check file.mp4");
    let data = std::fs::read(&path).expect("read file");
    let mut src = SliceSource::new(&data);
    let mp4 = Mp4::parse(&mut src).expect("parse mp4");
    println!(
        "duration={:.3}s title={:?} artist={:?} fragmented={}",
        mp4.duration_sec,
        mp4.tags.title_str(),
        mp4.tags.artist_str(),
        mp4.fragmented
    );
    for (name, track) in [("video", &mp4.video), ("audio", &mp4.audio)] {
        if let Some(track) = track {
            println!(
                "{} codec={} {}x{} timescale={} samples={} channels={} rate={} asc_len={} avcc_len={} edit_media_time={}",
                name,
                std::str::from_utf8(&track.codec).unwrap_or("????"),
                track.width,
                track.height,
                track.timescale,
                track.sample_count,
                track.channels,
                track.sample_rate,
                track.asc_len,
                track.codec_config_len,
                track.edit_media_time
            );
            let mut cursor = SampleCursor::new();
            let mut n = 0u32;
            let mut bytes = 0u64;
            let mut first_pts = f32::MAX;
            let mut last_pts = f32::MIN;
            let mut keys = 0u32;
            while let Some(info) = cursor.next(&mut src, track, mp4.movie_timescale) {
                assert!(info.offset + info.size as u64 <= data.len() as u64, "sample out of file");
                n += 1;
                bytes += info.size as u64;
                first_pts = first_pts.min(info.pts_sec);
                last_pts = last_pts.max(info.pts_sec);
                if info.keyframe {
                    keys += 1;
                }
            }
            println!(
                "  walked {} samples, {} bytes, pts {:.3}..{:.3}, keyframes {}",
                n, bytes, first_pts, last_pts, keys
            );
            assert_eq!(n, track.sample_count);
        } else {
            println!("{}: none", name);
        }
    }
}
