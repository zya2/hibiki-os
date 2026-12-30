//! MP4 (ISO BMFF) demultiplexer, written from the specification.
//! Read-only, streaming: box headers and sample tables are read on
//! demand through [`ByteSource`], so a multi-gigabyte download never
//! has to fit in RAM. Supports faststart and moov-at-end files,
//! 64-bit box sizes and chunk offsets, edit lists (initial offset /
//! empty-edit delay), composition offsets (B-frame presentation
//! times), sync-sample tables for seeking, and iTunes-style metadata
//! (title / artist / album / cover). Fragmented MP4 (moof) is
//! detected and reported as unsupported instead of freezing.

use crate::source::{set_tag, ByteSource, Tags};

#[derive(Clone, Copy, PartialEq)]
pub enum TrackKind {
    Video,
    Audio,
    Other,
}

#[derive(Clone, Copy)]
pub struct TableRef {
    pub offset: u64, // payload offset in file
    pub size: u64,   // payload size
}

impl TableRef {
    const fn empty() -> Self {
        Self { offset: 0, size: 0 }
    }
    fn present(&self) -> bool {
        self.size > 0
    }
}

#[derive(Clone, Copy)]
pub struct Mp4Track {
    pub kind: TrackKind,
    pub codec: [u8; 4],
    pub timescale: u32,
    pub duration_units: u64,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub sample_rate: u32,
    pub sample_count: u32,
    /// avcC payload (video) location in file.
    pub codec_config_offset: u64,
    pub codec_config_len: u64,
    /// AudioSpecificConfig bytes (audio), inline.
    pub asc: [u8; 64],
    pub asc_len: usize,
    // sample tables
    pub stts: TableRef,
    pub ctts: TableRef,
    pub stss: TableRef,
    pub stsc: TableRef,
    pub stsz: TableRef,
    pub stco: TableRef,
    pub co64: bool,
    /// Edit list: presentation starts this many media units in
    /// (media_time of the first non-empty edit), after an optional
    /// empty-edit delay in movie timescale units.
    pub edit_media_time: i64,
    pub edit_delay_movie_units: u64,
    pub edit_rate: i32,
}

impl Mp4Track {
    const fn empty() -> Self {
        Self {
            kind: TrackKind::Other,
            codec: [0; 4],
            timescale: 0,
            duration_units: 0,
            width: 0,
            height: 0,
            channels: 0,
            sample_rate: 0,
            sample_count: 0,
            codec_config_offset: 0,
            codec_config_len: 0,
            asc: [0; 64],
            asc_len: 0,
            stts: TableRef::empty(),
            ctts: TableRef::empty(),
            stss: TableRef::empty(),
            stsc: TableRef::empty(),
            stsz: TableRef::empty(),
            stco: TableRef::empty(),
            co64: false,
            edit_media_time: 0,
            edit_delay_movie_units: 0,
            edit_rate: 1,
        }
    }
    pub fn duration_seconds(&self) -> f32 {
        if self.timescale == 0 {
            0.0
        } else {
            self.duration_units as f32 / self.timescale as f32
        }
    }
    pub fn codec_is(&self, name: &[u8; 4]) -> bool {
        &self.codec == name
    }
}

pub struct Mp4 {
    pub movie_timescale: u32,
    pub duration_sec: f32,
    pub video: Option<Mp4Track>,
    pub audio: Option<Mp4Track>,
    pub tags: Tags,
    pub fragmented: bool,
}

#[derive(Clone, Copy)]
pub struct SampleInfo {
    pub index: u32,
    pub offset: u64,
    pub size: u32,
    /// Decode time in track timescale units.
    pub dts: u64,
    /// Presentation time in seconds (edit list applied).
    pub pts_sec: f32,
    pub duration_units: u32,
    pub keyframe: bool,
}

// ------------------------------------------------------------ helpers

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}
fn be64(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}
fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn read_at(src: &mut dyn ByteSource, offset: u64, buf: &mut [u8]) -> bool {
    if !src.seek(offset) {
        return false;
    }
    src.read_exact(buf)
}

fn read_u32_at(src: &mut dyn ByteSource, offset: u64) -> Option<u32> {
    let mut b = [0u8; 4];
    if read_at(src, offset, &mut b) {
        Some(be32(&b))
    } else {
        None
    }
}

struct BoxHead {
    kind: [u8; 4],
    start: u64,   // header start
    payload: u64, // payload start
    size: u64,    // total size including header
}

fn read_box_head(src: &mut dyn ByteSource, pos: u64, limit: u64) -> Option<BoxHead> {
    if pos + 8 > limit || pos + 8 > src.len() {
        return None;
    }
    let mut head = [0u8; 16];
    if !read_at(src, pos, &mut head[..8]) {
        return None;
    }
    let size32 = be32(&head[0..4]) as u64;
    let kind = [head[4], head[5], head[6], head[7]];
    let (size, header) = if size32 == 1 {
        if !read_at(src, pos + 8, &mut head[8..16]) {
            return None;
        }
        (be64(&head[8..16]), 16u64)
    } else if size32 == 0 {
        (limit - pos, 8u64)
    } else {
        (size32, 8u64)
    };
    if size < header || pos + size > limit + 8 {
        // tolerate a final box claiming slightly past the parent
        if size < header {
            return None;
        }
    }
    Some(BoxHead {
        kind,
        start: pos,
        payload: pos + header,
        size: size.min(limit.saturating_sub(pos).max(header)),
    })
}

impl BoxHead {
    fn end(&self) -> u64 {
        self.start + self.size
    }
    fn payload_len(&self) -> u64 {
        self.size - (self.payload - self.start)
    }
}

// ------------------------------------------------------------ parsing

struct Parser<'a> {
    src: &'a mut dyn ByteSource,
    mp4: Mp4,
    cur_track: Option<Mp4Track>,
    cur_handler: [u8; 4],
}

impl Mp4 {
    pub fn parse(src: &mut dyn ByteSource) -> Result<Mp4, &'static str> {
        let len = src.len();
        if len < 16 {
            return Err("file too small");
        }
        // ftyp sanity (also accepts files starting with moov/mdat/free)
        let first = read_box_head(src, 0, len).ok_or("bad box")?;
        if &first.kind != b"ftyp" && &first.kind != b"moov" && &first.kind != b"mdat"
            && &first.kind != b"free" && &first.kind != b"skip" && &first.kind != b"styp"
            && &first.kind != b"wide"
        {
            return Err("not an mp4");
        }
        let mut parser = Parser {
            src,
            mp4: Mp4 {
                movie_timescale: 1000,
                duration_sec: 0.0,
                video: None,
                audio: None,
                tags: Tags::empty(),
                fragmented: false,
            },
            cur_track: None,
            cur_handler: [0; 4],
        };
        parser.walk(0, len, 0);
        if parser.mp4.video.is_none() && parser.mp4.audio.is_none() {
            if parser.mp4.fragmented {
                return Err("fragmented mp4 unsupported");
            }
            return Err("no playable track");
        }
        // duration: movie header, else longest track
        if parser.mp4.duration_sec <= 0.0 {
            let mut best = 0.0f32;
            if let Some(v) = &parser.mp4.video {
                best = best.max(v.duration_seconds());
            }
            if let Some(a) = &parser.mp4.audio {
                best = best.max(a.duration_seconds());
            }
            parser.mp4.duration_sec = best;
        }
        Ok(parser.mp4)
    }
}

impl Parser<'_> {
    fn walk(&mut self, start: u64, end: u64, depth: usize) {
        if depth > 8 {
            return;
        }
        let mut pos = start;
        let mut guard = 0usize;
        while pos + 8 <= end {
            guard += 1;
            if guard > 4096 {
                break;
            }
            let head = match read_box_head(self.src, pos, end) {
                Some(h) => h,
                None => break,
            };
            if head.size == 0 {
                break;
            }
            match &head.kind {
                b"moov" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"udta" | b"dinf" => {
                    self.walk(head.payload, head.end(), depth + 1);
                }
                b"trak" => {
                    self.cur_track = Some(Mp4Track::empty());
                    self.cur_handler = [0; 4];
                    self.walk(head.payload, head.end(), depth + 1);
                    if let Some(track) = self.cur_track.take() {
                        self.finish_track(track);
                    }
                }
                b"meta" => {
                    // full box: 4 bytes version/flags before children
                    self.walk(head.payload + 4, head.end(), depth + 1);
                }
                b"ilst" => {
                    self.parse_ilst(head.payload, head.end());
                }
                b"moof" => {
                    self.mp4.fragmented = true;
                }
                b"mvhd" => self.parse_mvhd(&head),
                b"tkhd" => self.parse_tkhd(&head),
                b"mdhd" => self.parse_mdhd(&head),
                b"hdlr" => self.parse_hdlr(&head),
                b"elst" => self.parse_elst(&head),
                b"stsd" => self.parse_stsd(&head),
                b"stts" => self.set_table(&head, 0),
                b"ctts" => self.set_table(&head, 1),
                b"stss" => self.set_table(&head, 2),
                b"stsc" => self.set_table(&head, 3),
                b"stsz" => self.set_table(&head, 4),
                b"stco" => self.set_table(&head, 5),
                b"co64" => self.set_table(&head, 6),
                _ => {}
            }
            pos = head.end();
        }
    }

    fn finish_track(&mut self, mut track: Mp4Track) {
        if track.kind == TrackKind::Other {
            track.kind = match &self.cur_handler {
                b"vide" => TrackKind::Video,
                b"soun" => TrackKind::Audio,
                _ => TrackKind::Other,
            };
        }
        match track.kind {
            TrackKind::Video => {
                // Prefer an avc1 track; keep the first video otherwise
                // so the UI can explain an unsupported codec.
                let better = match &self.mp4.video {
                    None => true,
                    Some(existing) => !existing.codec_is(b"avc1") && track.codec_is(b"avc1"),
                };
                if better {
                    self.mp4.video = Some(track);
                }
            }
            TrackKind::Audio => {
                let better = match &self.mp4.audio {
                    None => true,
                    Some(existing) => !existing.codec_is(b"mp4a") && track.codec_is(b"mp4a"),
                };
                if better {
                    self.mp4.audio = Some(track);
                }
            }
            TrackKind::Other => {}
        }
    }

    fn set_table(&mut self, head: &BoxHead, which: u8) {
        if let Some(track) = self.cur_track.as_mut() {
            let table = TableRef {
                offset: head.payload,
                size: head.payload_len(),
            };
            match which {
                0 => track.stts = table,
                1 => track.ctts = table,
                2 => track.stss = table,
                3 => track.stsc = table,
                4 => {
                    track.stsz = table;
                    // sample_size(4) sample_count(4) after version/flags
                    if let Some(count) = read_u32_at(self.src, head.payload + 8) {
                        track.sample_count = count;
                    }
                }
                5 => {
                    track.stco = table;
                    track.co64 = false;
                }
                6 => {
                    track.stco = table;
                    track.co64 = true;
                }
                _ => {}
            }
        }
    }

    fn parse_mvhd(&mut self, head: &BoxHead) {
        let mut buf = [0u8; 32];
        let n = (head.payload_len() as usize).min(32);
        if !read_at(self.src, head.payload, &mut buf[..n]) || n < 20 {
            return;
        }
        let version = buf[0];
        let (timescale, duration) = if version == 1 {
            if n < 32 {
                return;
            }
            (be32(&buf[20..24]), be64(&buf[24..32]))
        } else {
            (be32(&buf[12..16]), be32(&buf[16..20]) as u64)
        };
        if timescale > 0 {
            self.mp4.movie_timescale = timescale;
            self.mp4.duration_sec = duration as f32 / timescale as f32;
        }
    }

    fn parse_tkhd(&mut self, head: &BoxHead) {
        // width/height are the last 8 bytes (16.16 fixed point)
        if head.payload_len() < 8 {
            return;
        }
        let mut buf = [0u8; 8];
        if read_at(self.src, head.end() - 8, &mut buf) {
            if let Some(track) = self.cur_track.as_mut() {
                track.width = be32(&buf[0..4]) >> 16;
                track.height = be32(&buf[4..8]) >> 16;
            }
        }
    }

    fn parse_mdhd(&mut self, head: &BoxHead) {
        let mut buf = [0u8; 32];
        let n = (head.payload_len() as usize).min(32);
        if !read_at(self.src, head.payload, &mut buf[..n]) || n < 20 {
            return;
        }
        let version = buf[0];
        let (timescale, duration) = if version == 1 {
            if n < 32 {
                return;
            }
            (be32(&buf[20..24]), be64(&buf[24..32]))
        } else {
            (be32(&buf[12..16]), be32(&buf[16..20]) as u64)
        };
        if let Some(track) = self.cur_track.as_mut() {
            track.timescale = timescale;
            track.duration_units = duration;
        }
    }

    fn parse_hdlr(&mut self, head: &BoxHead) {
        let mut buf = [0u8; 12];
        if read_at(self.src, head.payload, &mut buf) {
            self.cur_handler = [buf[8], buf[9], buf[10], buf[11]];
        }
    }

    fn parse_elst(&mut self, head: &BoxHead) {
        let mut buf = [0u8; 8];
        if !read_at(self.src, head.payload, &mut buf) {
            return;
        }
        let version = buf[0];
        let count = be32(&buf[4..8]);
        let mut pos = head.payload + 8;
        for _ in 0..count.min(16) {
            let (segment_duration, media_time, rate) = if version == 1 {
                let mut e = [0u8; 20];
                if !read_at(self.src, pos, &mut e) {
                    return;
                }
                pos += 20;
                (be64(&e[0..8]), be64(&e[8..16]) as i64, be16(&e[16..18]) as i16 as i32)
            } else {
                let mut e = [0u8; 12];
                if !read_at(self.src, pos, &mut e) {
                    return;
                }
                pos += 12;
                (
                    be32(&e[0..4]) as u64,
                    be32(&e[4..8]) as i32 as i64,
                    be16(&e[8..10]) as i16 as i32,
                )
            };
            if let Some(track) = self.cur_track.as_mut() {
                if media_time < 0 {
                    track.edit_delay_movie_units += segment_duration;
                } else if track.edit_media_time == 0 {
                    track.edit_media_time = media_time;
                    track.edit_rate = rate;
                }
            }
        }
    }

    fn parse_stsd(&mut self, head: &BoxHead) {
        // version/flags(4) entry_count(4) then sample entries
        let mut pos = head.payload + 8;
        let end = head.end();
        let mut guard = 0;
        while pos + 8 <= end && guard < 8 {
            guard += 1;
            let entry = match read_box_head(self.src, pos, end) {
                Some(e) => e,
                None => break,
            };
            if entry.size < 8 {
                break;
            }
            if guard == 1 {
                self.parse_sample_entry(&entry);
            }
            pos = entry.end();
        }
    }

    fn parse_sample_entry(&mut self, entry: &BoxHead) {
        let codec = entry.kind;
        // VisualSampleEntry: 78 bytes of fields before child boxes.
        // AudioSampleEntry: 28 bytes (version 0) before children.
        let is_video_codec = matches!(
            &codec,
            b"avc1" | b"avc3" | b"hev1" | b"hvc1" | b"vp09" | b"av01" | b"mp4v" | b"encv"
        );
        let is_audio_codec = matches!(&codec, b"mp4a" | b"enca" | b"ac-3" | b"ec-3" | b"Opus" | b"fLaC");
        let fields_len: u64 = if is_video_codec {
            78
        } else if is_audio_codec {
            28
        } else {
            8
        };
        // header already consumed: payload starts after size+type.
        let fields_start = entry.payload;
        if is_video_codec && entry.payload_len() >= 36 {
            let mut buf = [0u8; 36];
            if read_at(self.src, fields_start, &mut buf) {
                if let Some(track) = self.cur_track.as_mut() {
                    // width/height at offset 24/26 within the entry body
                    // (6 reserved + 2 ref + 2+2+12 predef/reserved)
                    track.width = be16(&buf[24..26]) as u32;
                    track.height = be16(&buf[26..28]) as u32;
                }
            }
        }
        if is_audio_codec && entry.payload_len() >= 28 {
            let mut buf = [0u8; 28];
            if read_at(self.src, fields_start, &mut buf) {
                if let Some(track) = self.cur_track.as_mut() {
                    let version = be16(&buf[8..10]);
                    track.channels = be16(&buf[16..18]) as u32;
                    track.sample_rate = be32(&buf[24..28]) >> 16;
                    if version == 1 && entry.payload_len() >= 44 {
                        // QuickTime v1: samplesPerPacket etc; rate may
                        // be refined by esds, keep the base values.
                    }
                }
            }
        }
        if let Some(track) = self.cur_track.as_mut() {
            track.codec = codec;
            if is_video_codec {
                track.kind = TrackKind::Video;
            } else if is_audio_codec {
                track.kind = TrackKind::Audio;
            }
        }
        // child boxes (avcC / esds / ...)
        let children_start = fields_start + fields_len;
        if children_start >= entry.end() {
            return;
        }
        let mut pos = children_start;
        let mut guard = 0;
        while pos + 8 <= entry.end() && guard < 32 {
            guard += 1;
            let child = match read_box_head(self.src, pos, entry.end()) {
                Some(c) => c,
                None => break,
            };
            if child.size < 8 {
                break;
            }
            match &child.kind {
                b"avcC" => {
                    if let Some(track) = self.cur_track.as_mut() {
                        track.codec_config_offset = child.payload;
                        track.codec_config_len = child.payload_len();
                    }
                }
                b"esds" => self.parse_esds(&child),
                _ => {}
            }
            pos = child.end();
        }
    }

    fn parse_esds(&mut self, head: &BoxHead) {
        // Full box, then MPEG-4 descriptors (tag/length, 0x80-style
        // expandable length). Find DecoderSpecificInfo (tag 0x05),
        // which holds the AudioSpecificConfig for AAC.
        let mut buf = [0u8; 512];
        let n = (head.payload_len() as usize).min(512);
        if n < 8 || !read_at(self.src, head.payload, &mut buf[..n]) {
            return;
        }
        let mut i = 4usize; // skip version/flags
        let mut guard = 0;
        while i + 2 <= n && guard < 64 {
            guard += 1;
            let tag = buf[i];
            i += 1;
            // expandable length
            let mut length = 0usize;
            for _ in 0..4 {
                if i >= n {
                    return;
                }
                let b = buf[i];
                i += 1;
                length = (length << 7) | (b & 0x7f) as usize;
                if b & 0x80 == 0 {
                    break;
                }
            }
            let avail = n.saturating_sub(i);
            let take = length.min(avail);
            match tag {
                0x03 => {
                    // ES_Descriptor: ES_ID(2) flags(1) [optional fields]
                    if take >= 3 {
                        let flags = buf[i + 2];
                        let mut skip = 3usize;
                        if flags & 0x80 != 0 {
                            skip += 2;
                        }
                        if flags & 0x40 != 0 {
                            if i + skip < n {
                                skip += 1 + buf[i + skip] as usize;
                            }
                        }
                        if flags & 0x20 != 0 {
                            skip += 2;
                        }
                        i += skip.min(take);
                        continue;
                    }
                }
                0x04 => {
                    // DecoderConfigDescriptor: objectType(1) streamType(1)
                    // bufferSize(3) maxBitrate(4) avgBitrate(4)
                    if take >= 13 {
                        i += 13;
                        continue;
                    }
                }
                0x05 => {
                    if let Some(track) = self.cur_track.as_mut() {
                        let copy = take.min(64);
                        track.asc[..copy].copy_from_slice(&buf[i..i + copy]);
                        track.asc_len = copy;
                    }
                    return;
                }
                _ => {}
            }
            i += take;
        }
    }

    fn parse_ilst(&mut self, start: u64, end: u64) {
        let mut pos = start;
        let mut guard = 0;
        while pos + 8 <= end && guard < 64 {
            guard += 1;
            let item = match read_box_head(self.src, pos, end) {
                Some(b) => b,
                None => break,
            };
            if item.size < 8 {
                break;
            }
            // inside: 'data' box (type flags 4 + locale 4 + value)
            let mut inner = item.payload;
            let mut inner_guard = 0;
            while inner + 8 <= item.end() && inner_guard < 8 {
                inner_guard += 1;
                let data = match read_box_head(self.src, inner, item.end()) {
                    Some(b) => b,
                    None => break,
                };
                if data.size < 8 {
                    break;
                }
                if &data.kind == b"data" && data.payload_len() > 8 {
                    let value_offset = data.payload + 8;
                    let value_len = data.payload_len() - 8;
                    match &item.kind {
                        [0xa9, b'n', b'a', b'm'] => {
                            self.read_tag_text(value_offset, value_len, 0);
                        }
                        [0xa9, b'A', b'R', b'T'] | b"aART" => {
                            self.read_tag_text(value_offset, value_len, 1);
                        }
                        [0xa9, b'a', b'l', b'b'] => {
                            self.read_tag_text(value_offset, value_len, 2);
                        }
                        b"covr" => {
                            self.mp4.tags.picture_offset = value_offset;
                            self.mp4.tags.picture_len = value_len;
                        }
                        _ => {}
                    }
                }
                inner = data.end();
            }
            pos = item.end();
        }
    }

    fn read_tag_text(&mut self, offset: u64, len: u64, which: u8) {
        let mut buf = [0u8; 256];
        let n = (len as usize).min(256);
        if n == 0 || !read_at(self.src, offset, &mut buf[..n]) {
            return;
        }
        let text = core::str::from_utf8(&buf[..n]).unwrap_or("");
        let text = text.trim_end_matches('\0');
        match which {
            0 => set_tag(&mut self.mp4.tags.title, &mut self.mp4.tags.title_len, text),
            1 => set_tag(&mut self.mp4.tags.artist, &mut self.mp4.tags.artist_len, text),
            _ => set_tag(&mut self.mp4.tags.album, &mut self.mp4.tags.album_len, text),
        }
    }
}

// ------------------------------------------------------ sample cursor

/// Sequential cursor over one track's samples. Table runs are
/// followed incrementally; each step reads only a few table entries.
pub struct SampleCursor {
    pub index: u32,
    // stts run
    stts_run: u32,
    stts_left: u32,
    stts_delta: u32,
    dts: u64,
    // ctts run
    ctts_run: u32,
    ctts_left: u32,
    ctts_offset: i64,
    // chunk mapping
    chunk: u32,               // 0-based
    sample_in_chunk: u32,
    samples_in_chunk: u32,
    stsc_run: u32,
    chunk_offset: u64,
    offset_in_chunk: u64,
    // stss scan position
    stss_pos: u32,
    stss_next: u32,
}

impl SampleCursor {
    pub const fn new() -> Self {
        Self {
            index: 0,
            stts_run: 0,
            stts_left: 0,
            stts_delta: 0,
            dts: 0,
            ctts_run: 0,
            ctts_left: 0,
            ctts_offset: 0,
            chunk: 0,
            sample_in_chunk: 0,
            samples_in_chunk: 0,
            stsc_run: 0,
            chunk_offset: 0,
            offset_in_chunk: 0,
            stss_pos: 0,
            stss_next: 0,
        }
    }

    fn table_u32(&self, src: &mut dyn ByteSource, table: &TableRef, entry: u32, field: u32) -> Option<u32> {
        // tables start with version/flags(4) + entry_count(4)
        read_u32_at(src, table.offset + 8 + (entry as u64) * 8 + (field as u64) * 4)
    }

    fn chunk_offset_at(&self, src: &mut dyn ByteSource, track: &Mp4Track, chunk: u32) -> Option<u64> {
        if track.co64 {
            let mut b = [0u8; 8];
            if read_at(src, track.stco.offset + 8 + chunk as u64 * 8, &mut b) {
                Some(be64(&b))
            } else {
                None
            }
        } else {
            read_u32_at(src, track.stco.offset + 8 + chunk as u64 * 4).map(|v| v as u64)
        }
    }

    fn samples_per_chunk(&mut self, src: &mut dyn ByteSource, track: &Mp4Track, chunk: u32) -> u32 {
        // stsc entries: (first_chunk 1-based, samples_per_chunk, desc)
        // entries are 12 bytes: read fields individually.
        let count = read_u32_at(src, track.stsc.offset + 4).unwrap_or(0);
        let mut result = 1u32;
        let mut run = 0u32;
        while run < count {
            let base = track.stsc.offset + 8 + run as u64 * 12;
            let first = read_u32_at(src, base).unwrap_or(0);
            let per = read_u32_at(src, base + 4).unwrap_or(1);
            if first == 0 || first > chunk + 1 {
                break;
            }
            result = per.max(1);
            run += 1;
        }
        self.stsc_run = run;
        result
    }

    fn sample_size(&self, src: &mut dyn ByteSource, track: &Mp4Track, index: u32) -> Option<u32> {
        // stsz: version/flags, sample_size, sample_count, [sizes]
        let uniform = read_u32_at(src, track.stsz.offset + 4)?;
        if uniform != 0 {
            return Some(uniform);
        }
        read_u32_at(src, track.stsz.offset + 12 + index as u64 * 4)
    }

    fn is_keyframe(&mut self, src: &mut dyn ByteSource, track: &Mp4Track, index: u32) -> bool {
        if !track.stss.present() {
            return true; // every sample is a sync sample
        }
        let count = read_u32_at(src, track.stss.offset + 4).unwrap_or(0);
        while self.stss_pos < count {
            if self.stss_next == 0 {
                self.stss_next = read_u32_at(src, track.stss.offset + 8 + self.stss_pos as u64 * 4)
                    .unwrap_or(0);
            }
            if self.stss_next == 0 || self.stss_next > index + 1 {
                break;
            }
            if self.stss_next == index + 1 {
                return true;
            }
            self.stss_pos += 1;
            self.stss_next = 0;
        }
        false
    }

    /// Info for the next sample, advancing the cursor.
    pub fn next(&mut self, src: &mut dyn ByteSource, track: &Mp4Track, movie_timescale: u32) -> Option<SampleInfo> {
        if self.index >= track.sample_count {
            return None;
        }
        // timing runs
        if self.stts_left == 0 {
            let count = self.table_u32(src, &track.stts, self.stts_run, 0)?;
            let delta = self.table_u32(src, &track.stts, self.stts_run, 1)?;
            self.stts_left = count;
            self.stts_delta = delta;
            self.stts_run += 1;
            if count == 0 {
                return None;
            }
        }
        let mut ctts_offset = 0i64;
        if track.ctts.present() {
            if self.ctts_left == 0 {
                let count = self.table_u32(src, &track.ctts, self.ctts_run, 0).unwrap_or(0);
                let offset = self.table_u32(src, &track.ctts, self.ctts_run, 1).unwrap_or(0);
                self.ctts_left = count;
                // version 1 offsets are signed; version 0 unsigned.
                let version = read_u32_at(src, track.ctts.offset).unwrap_or(0) >> 24;
                self.ctts_offset = if version == 1 {
                    offset as i32 as i64
                } else {
                    offset as i64
                };
                self.ctts_run += 1;
            }
            ctts_offset = self.ctts_offset;
            self.ctts_left = self.ctts_left.saturating_sub(1);
        }
        // chunk mapping
        if self.sample_in_chunk >= self.samples_in_chunk {
            if self.index > 0 || self.samples_in_chunk > 0 {
                self.chunk += 1;
            }
            self.samples_in_chunk = self.samples_per_chunk(src, track, self.chunk);
            self.chunk_offset = self.chunk_offset_at(src, track, self.chunk)?;
            self.sample_in_chunk = 0;
            self.offset_in_chunk = 0;
        }
        let size = self.sample_size(src, track, self.index)?;
        let offset = self.chunk_offset + self.offset_in_chunk;
        let keyframe = self.is_keyframe(src, track, self.index);
        let pts_units = self.dts as i64 + ctts_offset - track.edit_media_time;
        let delay_sec = if movie_timescale > 0 {
            track.edit_delay_movie_units as f32 / movie_timescale as f32
        } else {
            0.0
        };
        let pts_sec = if track.timescale > 0 {
            pts_units as f32 / track.timescale as f32 + delay_sec
        } else {
            0.0
        };
        let info = SampleInfo {
            index: self.index,
            offset,
            size,
            dts: self.dts,
            pts_sec,
            duration_units: self.stts_delta,
            keyframe,
        };
        // advance
        self.index += 1;
        self.sample_in_chunk += 1;
        self.offset_in_chunk += size as u64;
        self.dts += self.stts_delta as u64;
        self.stts_left -= 1;
        Some(info)
    }

    /// Reposition so the next sample is `index` (used for seeking).
    /// Rebuilds run state by scanning the tables from the start;
    /// table reads are small and seeks are rare.
    pub fn seek_to(&mut self, src: &mut dyn ByteSource, track: &Mp4Track, movie_timescale: u32, index: u32) {
        *self = SampleCursor::new();
        let target = index.min(track.sample_count);
        while self.index < target {
            if self.next(src, track, movie_timescale).is_none() {
                break;
            }
        }
    }
}

/// Find the sync sample at or before `seconds` (presentation time).
/// Returns (sample index, pts seconds). Without an stss table every
/// sample is sync, so the last sample at/before the target wins.
pub fn find_sync_sample(
    src: &mut dyn ByteSource,
    track: &Mp4Track,
    movie_timescale: u32,
    seconds: f32,
) -> (u32, f32) {
    let mut cursor = SampleCursor::new();
    let mut best = (0u32, 0.0f32);
    let mut guard = 0u32;
    while let Some(info) = cursor.next(src, track, movie_timescale) {
        guard += 1;
        if guard > 2_000_000 {
            break;
        }
        if info.keyframe && info.pts_sec <= seconds + 0.001 {
            best = (info.index, info.pts_sec);
        }
        if info.pts_sec > seconds + 2.0 && info.dts as f32 / track.timescale.max(1) as f32 > seconds + 2.0 {
            break;
        }
    }
    best
}

/// Find the first sample (any) whose presentation time is at/after
/// `seconds`; used to align audio after a video keyframe seek.
pub fn find_sample_at(
    src: &mut dyn ByteSource,
    track: &Mp4Track,
    movie_timescale: u32,
    seconds: f32,
) -> u32 {
    let mut cursor = SampleCursor::new();
    let mut last = 0u32;
    let mut guard = 0u32;
    while let Some(info) = cursor.next(src, track, movie_timescale) {
        guard += 1;
        if guard > 2_000_000 {
            break;
        }
        last = info.index;
        if info.pts_sec >= seconds - 0.001 {
            return info.index;
        }
    }
    last
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::source::SliceSource;
    use std::vec;
    use std::vec::Vec;

    fn bx(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
        v.extend_from_slice(kind);
        v.extend_from_slice(payload);
        v
    }
    fn full_bx(kind: &[u8; 4], version: u8, payload: &[u8]) -> Vec<u8> {
        let mut p = vec![version, 0, 0, 0];
        p.extend_from_slice(payload);
        bx(kind, &p)
    }

    /// Minimal MP4: ftyp, mdat (3 video samples), moov at end with a
    /// video track (avc1, ctts, stss) and title metadata.
    fn build_test_mp4() -> (Vec<u8>, u64) {
        let mut f = Vec::new();
        f.extend(bx(b"ftyp", b"isom\x00\x00\x02\x00isomiso2avc1mp41"));
        // mdat payload: sample sizes 10, 6, 6
        let mdat_payload_start = (f.len() + 8) as u64;
        let samples: [&[u8]; 3] = [b"0123456789", b"abcdef", b"ghijkl"];
        let mut mdat = Vec::new();
        for s in samples {
            mdat.extend_from_slice(s);
        }
        f.extend(bx(b"mdat", &mdat));

        // stbl children
        let mut avc1 = vec![0u8; 78];
        avc1[24..26].copy_from_slice(&1280u16.to_be_bytes());
        avc1[26..28].copy_from_slice(&720u16.to_be_bytes());
        avc1.extend(bx(b"avcC", &[1, 100, 0, 40, 0xff, 0xe1, 0, 0, 1, 0, 0]));
        let mut stsd_payload = Vec::new();
        stsd_payload.extend_from_slice(&1u32.to_be_bytes());
        stsd_payload.extend(bx(b"avc1", &avc1));
        let stsd = full_bx(b"stsd", 0, &stsd_payload);
        let mut stts_payload = Vec::new();
        stts_payload.extend_from_slice(&1u32.to_be_bytes());
        stts_payload.extend_from_slice(&3u32.to_be_bytes()); // count
        stts_payload.extend_from_slice(&1000u32.to_be_bytes()); // delta (30fps @30000)
        let stts = full_bx(b"stts", 0, &stts_payload);
        let mut ctts_payload = Vec::new();
        ctts_payload.extend_from_slice(&2u32.to_be_bytes());
        ctts_payload.extend_from_slice(&1u32.to_be_bytes());
        ctts_payload.extend_from_slice(&2000u32.to_be_bytes());
        ctts_payload.extend_from_slice(&2u32.to_be_bytes());
        ctts_payload.extend_from_slice(&0u32.to_be_bytes());
        let ctts = full_bx(b"ctts", 0, &ctts_payload);
        let mut stss_payload = Vec::new();
        stss_payload.extend_from_slice(&1u32.to_be_bytes());
        stss_payload.extend_from_slice(&1u32.to_be_bytes());
        let stss = full_bx(b"stss", 0, &stss_payload);
        let mut stsc_payload = Vec::new();
        stsc_payload.extend_from_slice(&1u32.to_be_bytes());
        stsc_payload.extend_from_slice(&1u32.to_be_bytes()); // first chunk
        stsc_payload.extend_from_slice(&3u32.to_be_bytes()); // per chunk
        stsc_payload.extend_from_slice(&1u32.to_be_bytes());
        let stsc = full_bx(b"stsc", 0, &stsc_payload);
        let mut stsz_payload = Vec::new();
        stsz_payload.extend_from_slice(&0u32.to_be_bytes()); // uniform size
        stsz_payload.extend_from_slice(&3u32.to_be_bytes()); // count
        for s in [10u32, 6, 6] {
            stsz_payload.extend_from_slice(&s.to_be_bytes());
        }
        let stsz = full_bx(b"stsz", 0, &stsz_payload);
        let mut stco_payload = Vec::new();
        stco_payload.extend_from_slice(&1u32.to_be_bytes());
        stco_payload.extend_from_slice(&(mdat_payload_start as u32).to_be_bytes());
        let stco = full_bx(b"stco", 0, &stco_payload);
        let mut stbl = Vec::new();
        for b in [stsd, stts, ctts, stss, stsc, stsz, stco] {
            stbl.extend(b);
        }
        let stbl = bx(b"stbl", &stbl);
        let minf = bx(b"minf", &stbl);
        // mdhd v0: creation, modification, timescale, duration
        let mut mdhd_payload = Vec::new();
        mdhd_payload.extend_from_slice(&0u32.to_be_bytes());
        mdhd_payload.extend_from_slice(&0u32.to_be_bytes());
        mdhd_payload.extend_from_slice(&30000u32.to_be_bytes());
        mdhd_payload.extend_from_slice(&3000u32.to_be_bytes());
        mdhd_payload.extend_from_slice(&[0x55, 0xc4, 0, 0]);
        let mdhd = full_bx(b"mdhd", 0, &mdhd_payload);
        let mut hdlr_payload = Vec::new();
        hdlr_payload.extend_from_slice(&0u32.to_be_bytes());
        hdlr_payload.extend_from_slice(b"vide");
        hdlr_payload.extend_from_slice(&[0u8; 12]);
        hdlr_payload.extend_from_slice(b"VideoHandler\0");
        let hdlr = full_bx(b"hdlr", 0, &hdlr_payload);
        let mut mdia = Vec::new();
        mdia.extend(mdhd);
        mdia.extend(hdlr);
        mdia.extend(minf);
        let mdia = bx(b"mdia", &mdia);
        // elst: media_time 1000 (one frame in)
        let mut elst_payload = Vec::new();
        elst_payload.extend_from_slice(&1u32.to_be_bytes());
        elst_payload.extend_from_slice(&100u32.to_be_bytes()); // segment dur
        elst_payload.extend_from_slice(&1000i32.to_be_bytes()); // media time
        elst_payload.extend_from_slice(&1i16.to_be_bytes());
        elst_payload.extend_from_slice(&0i16.to_be_bytes());
        let elst = full_bx(b"elst", 0, &elst_payload);
        let edts = bx(b"edts", &elst);
        let mut trak = Vec::new();
        trak.extend(edts);
        trak.extend(mdia);
        let trak = bx(b"trak", &trak);
        // mvhd
        let mut mvhd_payload = Vec::new();
        mvhd_payload.extend_from_slice(&0u32.to_be_bytes());
        mvhd_payload.extend_from_slice(&0u32.to_be_bytes());
        mvhd_payload.extend_from_slice(&1000u32.to_be_bytes());
        mvhd_payload.extend_from_slice(&100u32.to_be_bytes());
        mvhd_payload.extend_from_slice(&[0u8; 80]);
        let mvhd = full_bx(b"mvhd", 0, &mvhd_payload);
        // metadata title
        let mut data_payload = Vec::new();
        data_payload.extend_from_slice(&1u32.to_be_bytes()); // utf8
        data_payload.extend_from_slice(&0u32.to_be_bytes());
        data_payload.extend_from_slice("ドリームコアの画".as_bytes());
        let data = bx(b"data", &data_payload);
        let nam = bx(&[0xa9, b'n', b'a', b'm'], &data);
        let ilst = bx(b"ilst", &nam);
        let mut meta_payload = vec![0u8; 4];
        meta_payload.extend(ilst);
        let meta = bx(b"meta", &meta_payload);
        let udta = bx(b"udta", &meta);
        let mut moov = Vec::new();
        moov.extend(mvhd);
        moov.extend(trak);
        moov.extend(udta);
        f.extend(bx(b"moov", &moov));
        (f, mdat_payload_start)
    }

    #[test]
    fn parses_moov_at_end_and_tables() {
        let (data, mdat_start) = build_test_mp4();
        let mut src = SliceSource::new(&data);
        let mp4 = Mp4::parse(&mut src).expect("parse");
        assert_eq!(mp4.tags.title_str(), "ドリームコアの画");
        let video = mp4.video.expect("video");
        assert!(video.codec_is(b"avc1"));
        assert_eq!(video.width, 1280);
        assert_eq!(video.height, 720);
        assert_eq!(video.sample_count, 3);
        assert!(video.codec_config_len > 0);
        assert_eq!(video.edit_media_time, 1000);

        let mut cursor = SampleCursor::new();
        let s0 = cursor.next(&mut src, &video, mp4.movie_timescale).unwrap();
        assert_eq!(s0.offset, mdat_start);
        assert_eq!(s0.size, 10);
        assert!(s0.keyframe);
        // pts = (0 + 2000 - 1000) / 30000
        assert!((s0.pts_sec - 1000.0 / 30000.0).abs() < 0.001);
        let s1 = cursor.next(&mut src, &video, mp4.movie_timescale).unwrap();
        assert_eq!(s1.offset, mdat_start + 10);
        assert_eq!(s1.size, 6);
        assert!(!s1.keyframe);
        assert!((s1.pts_sec - 0.0).abs() < 0.001);
        let s2 = cursor.next(&mut src, &video, mp4.movie_timescale).unwrap();
        assert_eq!(s2.offset, mdat_start + 16);
        assert!(cursor.next(&mut src, &video, mp4.movie_timescale).is_none());

        let (idx, _) = find_sync_sample(&mut src, &video, mp4.movie_timescale, 0.05);
        assert_eq!(idx, 0);
    }

    #[test]
    fn rejects_garbage() {
        let data = [0u8; 64];
        let mut src = SliceSource::new(&data);
        assert!(Mp4::parse(&mut src).is_err());
        let data = b"not a real mp4 file at all......";
        let mut src = SliceSource::new(data);
        assert!(Mp4::parse(&mut src).is_err());
    }
}
