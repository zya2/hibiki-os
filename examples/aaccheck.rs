//! Host-side AAC check: decode the audio track of an MP4 with the
//! OS's own AAC decoder, write f32 stereo for reference comparison.
use oto_os::aac::AacDecoder;
use oto_os::mp4::{Mp4, SampleCursor};
use oto_os::source::SliceSource;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read file");
    let mut src = SliceSource::new(&data);
    let mp4 = Mp4::parse(&mut src).expect("parse mp4");
    let audio = mp4.audio.expect("audio track");
    let mut dec = AacDecoder::new();
    dec.configure(&audio.asc[..audio.asc_len]).expect("aac configure");
    println!("{}Hz ch{}", dec.sample_rate(), dec.channels());
    let mut out = std::fs::File::create(&args[2]).expect("create out");
    let mut cursor = SampleCursor::new();
    let mut pcm = vec![0f32; 8192];
    let mut total = 0usize;
    while let Some(info) = cursor.next(&mut src, &audio, mp4.movie_timescale) {
        let sample = &data[info.offset as usize..(info.offset + info.size as u64) as usize];
        match dec.decode_frame(sample, &mut pcm) {
            Ok(frames) => {
                total += frames;
                for &s in &pcm[..frames * 2] {
                    out.write_all(&s.to_le_bytes()).unwrap();
                }
            }
            Err(e) => println!("aac error at {}: {}", info.index, e),
        }
    }
    println!("decoded {} frames", total);
}
