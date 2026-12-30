//! USB Mass Storage Class, Bulk-Only Transport + SCSI command set,
//! written from the specifications (USB MSC BOT 1.0, SPC/SBC).
//! This module is the pure, host-testable part: Command Block Wrapper
//! and Command Status Wrapper encoding/decoding and the SCSI CDBs the
//! kernel needs to read a USB memory stick (INQUIRY, TEST UNIT READY,
//! REQUEST SENSE, READ CAPACITY, READ). The xHCI bulk transfers that
//! carry these bytes live in the kernel's xhci driver. Read-only:
//! no WRITE CDB is ever built, so the user's stick cannot be modified.

/// CBW signature "USBC".
pub const CBW_SIGNATURE: u32 = 0x4342_5355;
/// CSW signature "USBS".
pub const CSW_SIGNATURE: u32 = 0x5342_5355;
pub const CBW_LEN: usize = 31;
pub const CSW_LEN: usize = 13;

/// Direction flag in the CBW (bit 7): data flows device -> host.
pub const CBW_FLAG_IN: u8 = 0x80;
pub const CBW_FLAG_OUT: u8 = 0x00;

/// CSW status values.
pub const CSW_PASSED: u8 = 0;
pub const CSW_FAILED: u8 = 1;
pub const CSW_PHASE_ERROR: u8 = 2;

/// Build a 31-byte Command Block Wrapper around a SCSI CDB.
/// `transfer_len` is the data-stage length (0 = no data stage).
pub fn build_cbw(
    tag: u32,
    transfer_len: u32,
    data_in: bool,
    lun: u8,
    cdb: &[u8],
) -> [u8; CBW_LEN] {
    let mut cbw = [0u8; CBW_LEN];
    cbw[0..4].copy_from_slice(&CBW_SIGNATURE.to_le_bytes());
    cbw[4..8].copy_from_slice(&tag.to_le_bytes());
    cbw[8..12].copy_from_slice(&transfer_len.to_le_bytes());
    cbw[12] = if transfer_len == 0 {
        0
    } else if data_in {
        CBW_FLAG_IN
    } else {
        CBW_FLAG_OUT
    };
    cbw[13] = lun & 0x0f;
    let cdb_len = cdb.len().min(16);
    cbw[14] = cdb_len as u8;
    cbw[15..15 + cdb_len].copy_from_slice(&cdb[..cdb_len]);
    cbw
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Csw {
    pub tag: u32,
    pub residue: u32,
    pub status: u8,
}

/// Parse a Command Status Wrapper. Returns None on a bad signature
/// (a phase error: the caller should run BOT reset recovery).
pub fn parse_csw(data: &[u8]) -> Option<Csw> {
    if data.len() < CSW_LEN {
        return None;
    }
    let signature = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    if signature != CSW_SIGNATURE {
        return None;
    }
    Some(Csw {
        tag: u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        residue: u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
        status: data[12],
    })
}

// ---- SCSI CDBs -----------------------------------------------------

/// INQUIRY (0x12): standard inquiry data, allocation length bytes.
pub fn cdb_inquiry(alloc_len: u8) -> [u8; 6] {
    [0x12, 0, 0, 0, alloc_len, 0]
}

/// TEST UNIT READY (0x00).
pub fn cdb_test_unit_ready() -> [u8; 6] {
    [0x00, 0, 0, 0, 0, 0]
}

/// REQUEST SENSE (0x03).
pub fn cdb_request_sense(alloc_len: u8) -> [u8; 6] {
    [0x03, 0, 0, 0, alloc_len, 0]
}

/// READ CAPACITY (10) (0x25): last LBA + block length, 8 bytes back.
pub fn cdb_read_capacity10() -> [u8; 10] {
    [0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// READ CAPACITY (16) (0x9e/0x10): for media beyond 2 TiB at 512 B.
pub fn cdb_read_capacity16(alloc_len: u32) -> [u8; 16] {
    let mut cdb = [0u8; 16];
    cdb[0] = 0x9e;
    cdb[1] = 0x10; // service action: READ CAPACITY (16)
    cdb[10..14].copy_from_slice(&alloc_len.to_be_bytes());
    cdb
}

/// READ (10) (0x28): `blocks` logical blocks starting at `lba`.
pub fn cdb_read10(lba: u32, blocks: u16) -> [u8; 10] {
    let mut cdb = [0u8; 10];
    cdb[0] = 0x28;
    cdb[2..6].copy_from_slice(&lba.to_be_bytes());
    cdb[7..9].copy_from_slice(&blocks.to_be_bytes());
    cdb
}

/// READ (16) (0x88): 64-bit LBA variant.
pub fn cdb_read16(lba: u64, blocks: u32) -> [u8; 16] {
    let mut cdb = [0u8; 16];
    cdb[0] = 0x88;
    cdb[2..10].copy_from_slice(&lba.to_be_bytes());
    cdb[10..14].copy_from_slice(&blocks.to_be_bytes());
    cdb
}

/// Pick READ (10) when it can express the request, else READ (16).
/// Returns (cdb bytes, cdb length).
pub fn cdb_read(lba: u64, blocks: u32) -> ([u8; 16], usize) {
    if lba <= u32::MAX as u64 && blocks <= u16::MAX as u32 {
        let cdb10 = cdb_read10(lba as u32, blocks as u16);
        let mut cdb = [0u8; 16];
        cdb[..10].copy_from_slice(&cdb10);
        (cdb, 10)
    } else {
        (cdb_read16(lba, blocks), 16)
    }
}

// ---- Response parsing ----------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Inquiry {
    /// Peripheral device type (0 = direct-access block device).
    pub device_type: u8,
    /// Removable-media bit.
    pub removable: bool,
    pub vendor: [u8; 8],
    pub product: [u8; 16],
    pub revision: [u8; 4],
}

impl Inquiry {
    pub fn vendor_str(&self) -> &str {
        trim_ascii(&self.vendor)
    }
    pub fn product_str(&self) -> &str {
        trim_ascii(&self.product)
    }
}

fn trim_ascii(bytes: &[u8]) -> &str {
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b' ' || bytes[end - 1] == 0) {
        end -= 1;
    }
    let mut start = 0;
    while start < end && bytes[start] == b' ' {
        start += 1;
    }
    core::str::from_utf8(&bytes[start..end]).unwrap_or("")
}

pub fn parse_inquiry(data: &[u8]) -> Option<Inquiry> {
    if data.len() < 36 {
        return None;
    }
    let mut vendor = [0u8; 8];
    let mut product = [0u8; 16];
    let mut revision = [0u8; 4];
    vendor.copy_from_slice(&data[8..16]);
    product.copy_from_slice(&data[16..32]);
    revision.copy_from_slice(&data[32..36]);
    Some(Inquiry {
        device_type: data[0] & 0x1f,
        removable: data[1] & 0x80 != 0,
        vendor,
        product,
        revision,
    })
}

/// READ CAPACITY (10) response: (last LBA, block length in bytes).
/// A last LBA of 0xffff_ffff means "ask again with READ CAPACITY (16)".
pub fn parse_capacity10(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 8 {
        return None;
    }
    let last_lba = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let block_len = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
    Some((last_lba, block_len))
}

/// READ CAPACITY (16) response: (last LBA, block length in bytes).
pub fn parse_capacity16(data: &[u8]) -> Option<(u64, u32)> {
    if data.len() < 12 {
        return None;
    }
    let last_lba = u64::from_be_bytes([
        data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
    ]);
    let block_len = u32::from_be_bytes([data[8], data[9], data[10], data[11]]);
    Some((last_lba, block_len))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sense {
    pub sense_key: u8,
    pub asc: u8,
    pub ascq: u8,
}

impl Sense {
    /// UNIT ATTENTION (e.g. media changed / just powered up): retry
    /// after reading the sense data clears the condition.
    pub fn is_unit_attention(&self) -> bool {
        self.sense_key == 0x06
    }
    /// NOT READY, becoming ready (ASC 04/01) or no medium (04/00,
    /// 3a/00): the caller may wait and retry a bounded number of times.
    pub fn is_becoming_ready(&self) -> bool {
        self.sense_key == 0x02 && self.asc == 0x04 && self.ascq == 0x01
    }
    pub fn is_no_medium(&self) -> bool {
        self.sense_key == 0x02 && (self.asc == 0x3a || (self.asc == 0x04 && self.ascq == 0x00))
    }
}

/// Fixed-format sense data (response code 0x70/0x71).
pub fn parse_sense(data: &[u8]) -> Option<Sense> {
    if data.len() < 14 {
        return None;
    }
    let code = data[0] & 0x7f;
    if code != 0x70 && code != 0x71 {
        return None;
    }
    Some(Sense {
        sense_key: data[2] & 0x0f,
        asc: data[12],
        ascq: data[13],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cbw_layout_read10() {
        let cdb = cdb_read10(0x0102_0304, 128);
        let cbw = build_cbw(0xdead_beef, 65536, true, 2, &cdb);
        assert_eq!(&cbw[0..4], b"USBC");
        assert_eq!(u32::from_le_bytes(cbw[4..8].try_into().unwrap()), 0xdead_beef);
        assert_eq!(u32::from_le_bytes(cbw[8..12].try_into().unwrap()), 65536);
        assert_eq!(cbw[12], CBW_FLAG_IN);
        assert_eq!(cbw[13], 2);
        assert_eq!(cbw[14], 10);
        assert_eq!(&cbw[15..25], &cdb);
        assert!(cbw[25..].iter().all(|&b| b == 0));
        // CDB itself: opcode, big-endian LBA and block count.
        assert_eq!(cdb[0], 0x28);
        assert_eq!(&cdb[2..6], &[1, 2, 3, 4]);
        assert_eq!(&cdb[7..9], &[0, 128]);
    }

    #[test]
    fn cbw_no_data_stage_clears_direction() {
        let cbw = build_cbw(7, 0, true, 0, &cdb_test_unit_ready());
        assert_eq!(cbw[12], 0);
        assert_eq!(cbw[14], 6);
        assert_eq!(cbw[15], 0x00);
    }

    #[test]
    fn csw_parse_and_bad_signature() {
        let mut data = [0u8; 13];
        data[0..4].copy_from_slice(b"USBS");
        data[4..8].copy_from_slice(&42u32.to_le_bytes());
        data[8..12].copy_from_slice(&512u32.to_le_bytes());
        data[12] = CSW_FAILED;
        let csw = parse_csw(&data).expect("csw");
        assert_eq!(csw.tag, 42);
        assert_eq!(csw.residue, 512);
        assert_eq!(csw.status, CSW_FAILED);
        data[0] = b'X';
        assert!(parse_csw(&data).is_none());
        assert!(parse_csw(&data[..12]).is_none());
    }

    #[test]
    fn read_cdb_selection_10_vs_16() {
        let (cdb, len) = cdb_read(1000, 8);
        assert_eq!(len, 10);
        assert_eq!(cdb[0], 0x28);
        let (cdb, len) = cdb_read(0x1_0000_0000, 8);
        assert_eq!(len, 16);
        assert_eq!(cdb[0], 0x88);
        assert_eq!(&cdb[2..10], &0x1_0000_0000u64.to_be_bytes());
        assert_eq!(&cdb[10..14], &8u32.to_be_bytes());
        // Block count beyond READ(10) also forces READ(16).
        let (_, len) = cdb_read(0, 70_000);
        assert_eq!(len, 16);
    }

    #[test]
    fn inquiry_parse() {
        let mut data = [0u8; 36];
        data[0] = 0x00; // direct-access
        data[1] = 0x80; // removable
        data[8..16].copy_from_slice(b"QEMU    ");
        data[16..32].copy_from_slice(b"QEMU HARDDISK   ");
        data[32..36].copy_from_slice(b"2.5+");
        let inq = parse_inquiry(&data).expect("inquiry");
        assert_eq!(inq.device_type, 0);
        assert!(inq.removable);
        assert_eq!(inq.vendor_str(), "QEMU");
        assert_eq!(inq.product_str(), "QEMU HARDDISK");
        assert!(parse_inquiry(&data[..20]).is_none());
    }

    #[test]
    fn capacity_parse() {
        let mut data = [0u8; 8];
        data[0..4].copy_from_slice(&0x000f_ffffu32.to_be_bytes());
        data[4..8].copy_from_slice(&512u32.to_be_bytes());
        assert_eq!(parse_capacity10(&data), Some((0x000f_ffff, 512)));
        let mut data16 = [0u8; 32];
        data16[0..8].copy_from_slice(&0x2_0000_0000u64.to_be_bytes());
        data16[8..12].copy_from_slice(&4096u32.to_be_bytes());
        assert_eq!(parse_capacity16(&data16), Some((0x2_0000_0000, 4096)));
        assert_eq!(cdb_read_capacity16(32)[1], 0x10);
    }

    #[test]
    fn sense_parse_and_classification() {
        let mut data = [0u8; 18];
        data[0] = 0x70;
        data[2] = 0x06; // UNIT ATTENTION
        data[12] = 0x28; // not-ready-to-ready transition
        let sense = parse_sense(&data).expect("sense");
        assert!(sense.is_unit_attention());
        assert!(!sense.is_no_medium());
        data[2] = 0x02;
        data[12] = 0x3a;
        data[13] = 0x00;
        assert!(parse_sense(&data).unwrap().is_no_medium());
        data[12] = 0x04;
        data[13] = 0x01;
        assert!(parse_sense(&data).unwrap().is_becoming_ready());
        data[0] = 0x72; // descriptor format: not handled
        assert!(parse_sense(&data).is_none());
    }
}
