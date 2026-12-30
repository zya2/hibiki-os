//! Host-side H.264 decode benchmark + PSNR check with the OS's own
//! decoder. Usage: cargo run --release --example mp4bench --target
//! x86_64-unknown-linux-gnu -- file.mp4 [loops] [ref.yuv]
//! Prints per-loop fps and, when a reference YUV420p file (ffmpeg
//! output) is given, the mean PSNR over all frames/planes.
use oto_os::h264::H264Decoder;
use oto_os::mp4::{Mp4, SampleCursor};
use oto_os::source::{ByteSource, SliceSource};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let loops: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(3);
    let reference: Option<Vec<u8>> =
        args.get(3).map(|p| std::fs::read(p).expect("read ref yuv"));
    let data = std::fs::read(path).expect("read file");
    let mut src = SliceSource::new(&data);
    let mp4 = Mp4::parse(&mut src).expect("parse mp4");
    let video = mp4.video.expect("video track");
    let mut avcc = vec![0u8; video.codec_config_len as usize];
    assert!(src.seek(video.codec_config_offset));
    assert!(src.read_exact(&mut avcc));

    let mut best = f64::MAX;
    for lp in 0..loops {
        let mut dec = Box::new(std::mem::MaybeUninit::<H264Decoder>::uninit());
        unsafe { H264Decoder::init_at(dec.as_mut_ptr()) };
        let mut dec = unsafe { dec.assume_init() };
        dec.configure(&avcc).expect("h264 configure");
        let (w, h) = (dec.width() as usize, dec.height() as usize);
        let frame_bytes = w * h * 3 / 2;
        let mut cursor = SampleCursor::new();
        let mut frames = 0usize;
        let mut checksum: u64 = 0;
        let mut sse: f64 = 0.0;
        let mut npix: u64 = 0;
        let start = std::time::Instant::now();
        let mut handle = |dec: &H264Decoder,
                          frames: &mut usize,
                          checksum: &mut u64,
                          sse: &mut f64,
                          npix: &mut u64| {
            if let Some((y, u, v, ys, uvs, fw, fh)) = dec.display_planes() {
                let (fw, fh) = (fw as usize, fh as usize);
                // Cheap checksum over a sparse sample of the frame.
                let mut acc: u64 = 0;
                for row in (0..fh).step_by(37) {
                    for col in (0..fw).step_by(41) {
                        acc = acc.wrapping_add(y[row * ys + col] as u64);
                    }
                }
                *checksum = checksum.wrapping_add(acc);
                if let Some(r) = &reference {
                    let base = *frames * frame_bytes;
                    let mut plane = |p: &[u8],
                                     stride: usize,
                                     pw: usize,
                                     ph: usize,
                                     off: usize,
                                     sse: &mut f64,
                                     npix: &mut u64| {
                        for row in 0..ph {
                            for col in 0..pw {
                                let a = p[row * stride + col] as f64;
                                let b = r[base + off + row * pw + col] as f64;
                                *sse += (a - b) * (a - b);
                            }
                        }
                        *npix += (pw * ph) as u64;
                    };
                    plane(y, ys, fw, fh, 0, sse, npix);
                    plane(u, uvs, fw / 2, fh / 2, fw * fh, sse, npix);
                    plane(v, uvs, fw / 2, fh / 2, fw * fh * 5 / 4, sse, npix);
                }
                *frames += 1;
            }
        };
        while let Some(info) = cursor.next(&mut src, &video, mp4.movie_timescale) {
            let sample =
                &data[info.offset as usize..(info.offset + info.size as u64) as usize];
            match dec.decode_sample(sample) {
                Ok(Some(_)) => {
                    handle(&dec, &mut frames, &mut checksum, &mut sse, &mut npix)
                }
                Ok(None) => {}
                Err(e) => println!("h264 error at sample {}: {}", info.index, e),
            }
        }
        while dec.flush().is_some() {
            handle(&dec, &mut frames, &mut checksum, &mut sse, &mut npix);
        }
        let elapsed = start.elapsed().as_secs_f64();
        best = best.min(elapsed);
        print!(
            "loop {}: {} frames {}x{} in {:.3}s ({:.1} fps) checksum={}",
            lp,
            frames,
            w,
            h,
            elapsed,
            frames as f64 / elapsed,
            checksum
        );
        if reference.is_some() && npix > 0 {
            let mse = sse / npix as f64;
            let psnr = if mse > 0.0 {
                10.0 * (255.0f64 * 255.0 / mse).log10()
            } else {
                f64::INFINITY
            };
            print!(" psnr={:.2}dB", psnr);
        }
        println!();
        let st = dec.stat_cycles;
        let total = st[0] + st[4];
        if total > 0 {
            let pct = |v: u64| v as f64 * 100.0 / total as f64;
            println!(
                "  cycles/frame={} phases: slice_data={:.1}% mc={:.1}% residual_add={:.1}% deblock={:.1}% parse+other={:.1}%",
                total / frames.max(1) as u64,
                pct(st[0]),
                pct(st[1]),
                pct(st[2]),
                pct(st[4]),
                pct(st[0].saturating_sub(st[1] + st[2]))
            );
        }
    }
    println!("best: {:.3}s", best);
}
