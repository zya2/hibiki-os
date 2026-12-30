//! Byte source abstraction shared by the from-scratch decoders
//! (WAV / MP3 / FLAC). The kernel backs this with a FAT file on an
//! AHCI disk; host tests back it with a memory slice. Streaming: the
//! decoders pull only the bytes they need, so multi-hour files never
//! have to fit in RAM.

pub trait ByteSource {
    /// Read up to `buf.len()` bytes; returns bytes read (0 = EOF).
    fn read(&mut self, buf: &mut [u8]) -> usize;
    /// Seek to absolute byte position. Returns false if unsupported.
    fn seek(&mut self, pos: u64) -> bool;
    fn len(&self) -> u64;
    fn pos(&self) -> u64;
    fn read_exact(&mut self, buf: &mut [u8]) -> bool {
        let mut done = 0;
        while done < buf.len() {
            let n = self.read(&mut buf[done..]);
            if n == 0 {
                return false;
            }
            done += n;
        }
        true
    }
}

/// In-memory source (host tests, embedded samples).
pub struct SliceSource<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceSource<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl ByteSource for SliceSource<'_> {
    fn read(&mut self, buf: &mut [u8]) -> usize {
        let avail = self.data.len().saturating_sub(self.pos);
        let n = avail.min(buf.len());
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
    fn seek(&mut self, pos: u64) -> bool {
        if pos > self.data.len() as u64 {
            return false;
        }
        self.pos = pos as usize;
        true
    }
    fn len(&self) -> u64 {
        self.data.len() as u64
    }
    fn pos(&self) -> u64 {
        self.pos as u64
    }
}

/// Metadata extracted from tags (ID3 / Vorbis comment). Fixed buffers:
/// the kernel has no allocator. Strings are UTF-8, truncated cleanly.
#[derive(Clone, Copy)]
pub struct Tags {
    pub title: [u8; 96],
    pub title_len: usize,
    pub artist: [u8; 96],
    pub artist_len: usize,
    pub album: [u8; 96],
    pub album_len: usize,
    /// Byte range of an embedded picture (JPEG/PNG) in the file, if any.
    pub picture_offset: u64,
    pub picture_len: u64,
}

impl Tags {
    pub const fn empty() -> Self {
        Self {
            title: [0; 96],
            title_len: 0,
            artist: [0; 96],
            artist_len: 0,
            album: [0; 96],
            album_len: 0,
            picture_offset: 0,
            picture_len: 0,
        }
    }
    pub fn title_str(&self) -> &str {
        core::str::from_utf8(&self.title[..self.title_len]).unwrap_or("")
    }
    pub fn artist_str(&self) -> &str {
        core::str::from_utf8(&self.artist[..self.artist_len]).unwrap_or("")
    }
    pub fn album_str(&self) -> &str {
        core::str::from_utf8(&self.album[..self.album_len]).unwrap_or("")
    }
}

/// Copy a UTF-8 string into a fixed buffer without splitting a codepoint.
pub fn set_tag(buf: &mut [u8; 96], len: &mut usize, text: &str) {
    let bytes = text.as_bytes();
    let mut n = bytes.len().min(95);
    while n > 0 && core::str::from_utf8(&bytes[..n]).is_err() {
        n -= 1;
    }
    buf[..n].copy_from_slice(&bytes[..n]);
    *len = n;
}
