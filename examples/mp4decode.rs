//! Host-side full MP4 decode check: demux + H.264 + AAC with the
//! OS's own decoders, writing raw YUV420p video and f32 stereo
//! audio for comparison against ffmpeg reference output.
//! Usage: cargo run --example mp4decode --target
//! x86_64-unknown-linux-gnu -- file.mp4 out.yuv out.f32
use oto_os::aac::AacDecoder;
use oto_os::h264::H264Decoder;
use oto_os::mp4::{Mp4, SampleCursor};
use oto_os::source::{ByteSource, SliceSource};
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let data = std::fs::read(path).expect("read file");
    let mut src = SliceSource::new(&data);
    let mp4 = Mp4::parse(&mut src).expect("parse mp4");
    println!(
        "duration={:.3} title={:?}",
        mp4.duration_sec,
        mp4.tags.title_str()
    );

    // ---- video ----
    if let Some(video) = mp4.video {
        if video.codec_is(b"avc1") || video.codec_is(b"avc3") {
            let mut avcc = vec![0u8; video.codec_config_len as usize];
            assert!(src.seek(video.codec_config_offset));
            assert!(src.read_exact(&mut avcc));
            let mut dec = Box::new(std::mem::MaybeUninit::<H264Decoder>::uninit());
            unsafe { H264Decoder::init_at(dec.as_mut_ptr()) };
            let mut dec = unsafe { dec.assume_init() };
            dec.configure(&avcc).expect("h264 configure");
            println!("video {}x{} samples={}", dec.width(), dec.height(), video.sample_count);
            let mut out = std::fs::File::create(&args[2]).expect("create yuv out");
            let mut cursor = SampleCursor::new();
            let mut frames = 0u32;
            let start = std::time::Instant::now();
            let mut write_frame = |dec: &H264Decoder, out: &mut std::fs::File| {
                if let Some((y, u, v, ys, uvs, w, h)) = dec.display_planes() {
                    for row in 0..h as usize {
                        out.write_all(&y[row * ys..row * ys + w as usize]).unwrap();
                    }
                    for row in 0..(h as usize / 2) {
                        out.write_all(&u[row * uvs..row * uvs + w as usize / 2]).unwrap();
                    }
                    for row in 0..(h as usize / 2) {
                        out.write_all(&v[row * uvs..row * uvs + w as usize / 2]).unwrap();
                    }
                }
            };
            while let Some(info) = cursor.next(&mut src, &video, mp4.movie_timescale) {
                let sample = &data[info.offset as usize..(info.offset + info.size as u64) as usize];
                match dec.decode_sample(sample) {
                    Ok(Some(_)) => {
                        frames += 1;
                        write_frame(&dec, &mut out);
                    }
                    Ok(None) => {}
                    Err(e) => println!("h264 error at sample {}: {}", info.index, e),
                }
            }
            while let Some(_) = dec.flush() {
                frames += 1;
                write_frame(&dec, &mut out);
            }
            let elapsed = start.elapsed().as_secs_f32();
            println!(
                "decoded {} frames in {:.2}s ({:.1} fps)",
                frames,
                elapsed,
                frames as f32 / elapsed.max(0.001)
            );
        } else {
            println!("video codec unsupported: {:?}", std::str::from_utf8(&video.codec));
        }
    }

    // ---- audio ----
    if let Some(audio) = mp4.audio {
        if audio.codec_is(b"mp4a") && audio.asc_len > 0 {
            let mut dec = AacDecoder::new();
            dec.configure(&audio.asc[..audio.asc_len]).expect("aac configure");
            println!(
                "audio {}Hz ch{} samples={}",
                dec.sample_rate(),
                dec.channels(),
                audio.sample_count
            );
            let mut out = std::fs::File::create(&args[3]).expect("create audio out");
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
                    Err(e) => println!("aac error at sample {}: {}", info.index, e),
                }
            }
            println!("decoded {} audio frames", total);
        }
    }
}
