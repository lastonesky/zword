//! Decoding of LE/LX (Linear Executable) images, including DOS/4GW protected
//! mode programs.
//!
//! A DOS/4GW executable starts with an MZ stub whose `e_lfanew` points at an
//! `LE` header (DOS/16, DOS/4, OS/2 2.x and Windows VxDs share the linear
//! executable format). Unlike a PE or NE image, an LE image does not store its
//! code and data contiguously in the file: the Object Page Map scatters 4 KiB
//! pages through the Data Pages section, and the Fixup Record Table patches
//! pointers and displacements after the pages are loaded.
//!
//! zword materializes each object's laid-out bytes (pages concatenated, fixups
//! applied) into an in-memory overlay appended to the original file bytes, and
//! maps each object segment onto that overlay. The resulting image has a flat
//! 32-bit address space, uses the object bases declared in the header (or
//! assigns 1 MiB-aligned windows when a DOS extender left them zero, following
//! the Ghidra LX loader's convention), and can be disassembled and analyzed
//! like any other 32-bit x86 image. Import fixups are recorded but their bytes
//! are left untouched: their runtime values come from the DOS extender, not
//! from the image.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};

use crate::image::{ImageInfo, Segment};

/// Image format name of an LE (DOS/4GW, DOS/16, VxD) module.
pub const FORMAT_LE: &str = "le";
/// Image format name of an LX (OS/2 2.x) module.
pub const FORMAT_LX: &str = "lx";
/// Linear executables targeted by zword are 32-bit x86 protected-mode code.
pub const ARCHITECTURE: &str = "i386";

/// The 0xb0-byte LE/LX header (the VxD extension at 0xb0 is not needed for
/// loading).
const HEADER_SIZE: usize = 0xb0;
const OBJECT_ENTRY_SIZE: usize = 24;
const MAX_OBJECTS: u32 = 65_536;
const MAX_PAGES: u32 = 1 << 20;
const MAX_FIXUP_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MAPPED_BYTES: u64 = 256 * 1024 * 1024;
const MAX_WARNINGS: usize = 32;
const MAX_NAME_BYTES: u64 = 1024 * 1024;
const MAX_IMPORT_MODULES: u32 = 4096;
const MAX_ENTRY_BYTES: u64 = 1024 * 1024;
/// Size in bytes of each synthetic import thunk (`ret` plus NOP padding).
const THUNK_SIZE: u64 = 4;

const TARGET_IMPORT_ORDINAL: u8 = 1;
const TARGET_IMPORT_NAME: u8 = 2;
const TARGET_IMPORT_ENTRY: u8 = 3;

const OBJ_READABLE: u32 = 0x0001;
const OBJ_WRITEABLE: u32 = 0x0002;
const OBJ_EXECUTABLE: u32 = 0x0004;

const TARGET_TYPE_MASK: u8 = 0x03;
const TARGET_INTERNAL: u8 = 0x00;
const TARGET_ADDITIVE: u8 = 0x04;
const TARGET_32BIT_OFFSET: u8 = 0x10;
const TARGET_32BIT_ADDITIVE: u8 = 0x20;
const TARGET_16BIT_OBJECT: u8 = 0x40;
const TARGET_8BIT_ORDINAL: u8 = 0x80;
const SOURCE_ALIAS: u8 = 0x10;
const SOURCE_LIST: u8 = 0x20;
const SOURCE_MASK: u8 = 0x0f;

const SRC_BYTE: u8 = 0;
const SRC_SELECTOR16: u8 = 2;
const SRC_PTR1616: u8 = 3;
const SRC_OFFSET16: u8 = 5;
const SRC_PTR1632: u8 = 6;
const SRC_OFFSET32: u8 = 7;
const SRC_OFFSET32_SELF: u8 = 8;

/// The two linear executable variants zword decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearFormat {
    Le,
    Lx,
}

impl LinearFormat {
    pub fn from_signature(signature: &[u8; 2]) -> Option<Self> {
        match signature {
            b"LE" => Some(Self::Le),
            b"LX" => Some(Self::Lx),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Le => FORMAT_LE,
            Self::Lx => FORMAT_LX,
        }
    }
}

/// The 0xb0-byte linear executable header.
#[derive(Debug, Clone)]
pub struct LinearHeader {
    pub format: LinearFormat,
    pub format_level: u32,
    pub cpu: u16,
    pub os: u16,
    pub version: u32,
    pub flags: u32,
    pub page_count: u32,
    pub entry_object: u32,
    pub entry_offset: u32,
    pub stack_object: u32,
    pub stack_offset: u32,
    pub page_size: u32,
    /// LE: bytes on the last physical data page; LX: page offset shift.
    pub last_page_size_or_shift: u32,
    pub object_table_offset: u32,
    pub object_count: u32,
    pub page_table_offset: u32,
    pub iterated_pages_offset: u32,
    pub fixup_page_table_offset: u32,
    pub fixup_record_table_offset: u32,
    /// Header-relative offset of the Import Module Name Table.
    pub import_module_name_table_offset: u32,
    pub import_module_name_count: u32,
    /// Header-relative offset of the Import Procedure Name Table.
    pub import_procedure_name_table_offset: u32,
    /// Header-relative offset of the Resident Name Table.
    pub resident_name_table_offset: u32,
    /// Header-relative offset of the Entry Table.
    pub entry_table_offset: u32,
    /// Header-relative offset of the Module Format Directives Table.
    pub directives_table_offset: u32,
    /// File-absolute offset of the Data Pages section.
    pub data_pages_offset: u32,
    /// File-relative offset of the Non-Resident Name Table.
    pub nonresident_name_table_offset: u32,
    pub nonresident_name_table_length: u32,
    pub fixup_section_size: u32,
}

/// One entry of the Object Table.
#[derive(Debug, Clone)]
pub struct LinearObject {
    /// Object number, from 1.
    pub number: u32,
    /// Virtual size of the object in memory.
    pub size: u32,
    /// Base address declared in the header (0 when the extender assigns it).
    pub base: u32,
    pub flags: u32,
    /// First entry in the Object Page Map, from 1.
    pub page_table_index: u32,
    pub page_count: u32,
    /// The linear address zword maps this object at.
    pub address: u64,
}

impl LinearObject {
    fn permissions(&self) -> &'static str {
        match (
            self.flags & OBJ_READABLE != 0,
            self.flags & OBJ_WRITEABLE != 0,
            self.flags & OBJ_EXECUTABLE != 0,
        ) {
            (true, true, true) => "rwx",
            (true, true, false) => "rw-",
            (true, false, true) => "r-x",
            (true, false, false) => "r--",
            (false, true, true) => "-wx",
            (false, true, false) => "-w-",
            (false, false, true) => "--x",
            (false, false, false) => "---",
        }
    }
}

/// How one logical page is stored in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageKind {
    Legal,
    Iterated,
    Invalid,
    Zero,
    Range,
}

/// One entry of the Object Page Map, resolved to a file offset.
#[derive(Debug, Clone)]
pub struct PageEntry {
    pub kind: PageKind,
    /// Absolute file offset of this page's stored bytes (for legal/iterated).
    pub file_offset: u64,
    /// Number of bytes stored in the file for this page.
    pub data_size: u64,
}

/// One decoded fixup record, with its resolved source address.
#[derive(Debug, Clone)]
pub struct LinearFixup {
    pub source_type: u8,
    pub target_flags: u8,
    /// One-based logical page number (index into the Fixup Page Table).
    pub page: u32,
    pub source_offset: i32,
    /// Target object number (1-based) for internal fixups, module ordinal for
    /// imports.
    pub object_number: u32,
    pub target_offset: u32,
    pub additive: u32,
    /// Module ordinal and imported ordinal/name-table offset for imports.
    pub ordinal_index: u32,
    pub ordinal_number: u32,
    pub imported: bool,
    /// Linear address of the patch site, when it lies in a mapped object.
    pub source_address: Option<u64>,
}

/// An entry of the LE/LX Entry Table, resolved to a linear address when its
/// object is present in the image.
#[derive(Debug, Clone)]
pub struct LeEntry {
    pub ordinal: u32,
    pub object_number: u16,
    pub offset: u32,
    pub flags: u8,
    pub exported: bool,
    pub address: Option<u64>,
    pub name: Option<String>,
}

/// An import fixup resolved through the Import Module and Procedure Name
/// Tables.
#[derive(Debug, Clone)]
pub struct LeImport {
    /// Linear address of the patch slot.
    pub source_address: u64,
    pub module_ordinal: u32,
    pub module: Option<String>,
    pub procedure: Option<String>,
    pub by_name: bool,
    /// Human-readable `module!procedure` (or ordinal) form.
    pub display_name: String,
}

/// Names recovered from an LE/LX module's name, entry and import tables.
#[derive(Debug, Default, Clone)]
pub struct LeSymbols {
    pub module_name: Option<String>,
    pub entries: Vec<LeEntry>,
    pub imports: Vec<LeImport>,
    /// Import fixup slot address -> (procedure name, module name).
    pub import_slots: BTreeMap<u64, (String, Option<String>)>,
    /// Synthetic import thunk address -> (procedure name, module name).
    pub thunks: BTreeMap<u64, (String, Option<String>)>,
    /// Resolved entry address -> (name, exported).
    pub entry_names: BTreeMap<u64, (String, bool)>,
}

/// The laid-out LE/LX image: an overlay of relocated object bytes plus the
/// image metadata and diagnostics.
pub struct LinearImage {
    pub format: LinearFormat,
    pub info: ImageInfo,
    /// Object bytes to append after the original file bytes.
    pub overlay: Arc<[u8]>,
    pub header: LinearHeader,
    pub objects: Vec<LinearObject>,
    pub fixups: Vec<LinearFixup>,
    pub symbols: LeSymbols,
    pub warnings: Vec<String>,
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn be32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn read_at<R: Read + Seek>(source: &mut R, offset: u64, bytes: &mut [u8]) -> Result<()> {
    source
        .seek(SeekFrom::Start(offset))
        .with_context(|| format!("seeking to 0x{offset:x}"))?;
    source
        .read_exact(bytes)
        .with_context(|| format!("reading 0x{offset:x}"))
}

fn fits(offset: u64, size: u64, length: u64) -> bool {
    offset.checked_add(size).is_some_and(|end| end <= length)
}

fn read_header<R: Read + Seek>(source: &mut R, offset: u64, length: u64) -> Result<LinearHeader> {
    ensure!(
        fits(offset, HEADER_SIZE as u64, length),
        "truncated LE/LX header"
    );
    let mut raw = [0u8; HEADER_SIZE];
    read_at(source, offset, &mut raw)?;
    let format = LinearFormat::from_signature(&raw[0..2].try_into().unwrap())
        .context("not an LE or LX header")?;
    ensure!(
        raw[2] == 0 && raw[3] == 0,
        "only little-endian LE/LX images are supported"
    );
    let page_size = u32_at(&raw, 0x28);
    ensure!(
        (1..=65_536).contains(&page_size),
        "invalid LE/LX page size {page_size}"
    );
    let header = LinearHeader {
        format,
        format_level: u32_at(&raw, 0x04),
        cpu: u16_at(&raw, 0x08),
        os: u16_at(&raw, 0x0a),
        version: u32_at(&raw, 0x0c),
        flags: u32_at(&raw, 0x10),
        page_count: u32_at(&raw, 0x14),
        entry_object: u32_at(&raw, 0x18),
        entry_offset: u32_at(&raw, 0x1c),
        stack_object: u32_at(&raw, 0x20),
        stack_offset: u32_at(&raw, 0x24),
        page_size,
        last_page_size_or_shift: u32_at(&raw, 0x2c),
        object_table_offset: u32_at(&raw, 0x40),
        object_count: u32_at(&raw, 0x44),
        page_table_offset: u32_at(&raw, 0x48),
        iterated_pages_offset: u32_at(&raw, 0x4c),
        fixup_page_table_offset: u32_at(&raw, 0x68),
        fixup_record_table_offset: u32_at(&raw, 0x6c),
        import_module_name_table_offset: u32_at(&raw, 0x70),
        import_module_name_count: u32_at(&raw, 0x74),
        import_procedure_name_table_offset: u32_at(&raw, 0x78),
        data_pages_offset: u32_at(&raw, 0x80),
        resident_name_table_offset: u32_at(&raw, 0x58),
        entry_table_offset: u32_at(&raw, 0x5c),
        directives_table_offset: u32_at(&raw, 0x60),
        nonresident_name_table_offset: u32_at(&raw, 0x88),
        nonresident_name_table_length: u32_at(&raw, 0x8c),
        fixup_section_size: u32_at(&raw, 0x30),
    };
    ensure!(
        header.object_count > 0 && header.object_count <= MAX_OBJECTS,
        "invalid object count {}",
        header.object_count
    );
    ensure!(
        header.page_count <= MAX_PAGES,
        "invalid page count {}",
        header.page_count
    );
    let object_table = u64::from(header.object_table_offset)
        .checked_add(offset)
        .context("object table offset overflow")?;
    ensure!(
        fits(
            object_table,
            u64::from(header.object_count) * OBJECT_ENTRY_SIZE as u64,
            length
        ),
        "the LE/LX object table does not fit in the file"
    );
    let page_table = u64::from(header.page_table_offset)
        .checked_add(offset)
        .context("object page table offset overflow")?;
    let page_entry_size = match format {
        LinearFormat::Le => 4,
        LinearFormat::Lx => 8,
    };
    ensure!(
        fits(
            page_table,
            u64::from(header.page_count) * page_entry_size,
            length
        ),
        "the LE/LX object page table does not fit in the file"
    );
    let fixup_table = u64::from(header.fixup_page_table_offset)
        .checked_add(offset)
        .context("fixup page table offset overflow")?;
    ensure!(
        fits(fixup_table, (u64::from(header.page_count) + 1) * 4, length),
        "the LE/LX fixup page table does not fit in the file"
    );
    if format == LinearFormat::Lx {
        ensure!(
            header.last_page_size_or_shift <= 16,
            "invalid LX page offset shift {}",
            header.last_page_size_or_shift
        );
    }
    Ok(header)
}

/// Where a linear executable lives in its file. `mz_offset` is the base the
/// header's Data Pages offset is relative to: zero for an unbound image or a
/// standard MZ stub with `e_lfarlc == 0x40`, the secondary MZ header (after
/// the DOS/16 "BW" chain) for a DOS/4G style spliced stub.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearLocation {
    pub format: LinearFormat,
    pub header_offset: u64,
    pub mz_offset: u64,
}

/// Find a linear executable header in `source`: either an `LE`/`LX` signature
/// at offset zero (an unbound executable), or one after an MZ DOS stub.
/// Returns the format and the absolute file offset of the LE/LX header.
pub fn probe<R: Read + Seek>(source: &mut R) -> Result<Option<(LinearFormat, u64)>> {
    Ok(locate(source)?.map(|at| (at.format, at.header_offset)))
}

/// Like [`probe`], also reporting the base offset the Data Pages offset is
/// relative to.
pub fn locate<R: Read + Seek>(source: &mut R) -> Result<Option<LinearLocation>> {
    let length = source.seek(SeekFrom::End(0))?;
    if length < 2 {
        return Ok(None);
    }
    let mut signature = [0u8; 2];
    read_at(source, 0, &mut signature)?;
    if let Some(format) = LinearFormat::from_signature(&signature)
        && read_header(source, 0, length).is_ok()
    {
        return Ok(Some(LinearLocation {
            format,
            header_offset: 0,
            mz_offset: 0,
        }));
    }
    if length < 0x40 {
        return Ok(None);
    }
    let mut dos = [0u8; 0x40];
    read_at(source, 0, &mut dos)?;
    if &dos[..2] != b"MZ" {
        return Ok(None);
    }
    // Standard MZ stub: e_lfanew at 0x3c is absolute.
    let standard = u32_at(&dos, 0x3c) as u64;
    if fits(standard, 2, length) {
        read_at(source, standard, &mut signature)?;
        if let Some(format) = LinearFormat::from_signature(&signature)
            && read_header(source, standard, length).is_ok()
        {
            return Ok(Some(LinearLocation {
                format,
                header_offset: standard,
                mz_offset: 0,
            }));
        }
    }
    // DOS/16 "BW" spliced headers (e_lfarlc != 0x40): walk the chain of
    // BW headers to the secondary MZ header, then follow its e_lfanew.
    if u16_at(&dos, 0x18) != 0x40 {
        let e_cp = u16_at(&dos, 0x04);
        let e_cblp = u16_at(&dos, 0x02);
        let mut at = u64::from(e_cp.saturating_sub(1)) * 512 + u64::from(e_cblp);
        for _ in 0..64 {
            if at == 0 || !fits(at, 0x20, length) {
                break;
            }
            let mut bw = [0u8; 0x20];
            read_at(source, at, &mut bw)?;
            if &bw[..2] != b"BW" {
                break;
            }
            let next = u32_at(&bw, 0x1c) as u64;
            if next == 0 || next <= at || next >= length {
                break;
            }
            at = next;
        }
        if fits(at, 0x40, length) {
            let mut secondary = [0u8; 0x40];
            read_at(source, at, &mut secondary)?;
            if &secondary[..2] == b"MZ" {
                let header = at + u32_at(&secondary, 0x3c) as u64;
                if fits(header, 2, length) {
                    read_at(source, header, &mut signature)?;
                    if let Some(format) = LinearFormat::from_signature(&signature)
                        && read_header(source, header, length).is_ok()
                    {
                        return Ok(Some(LinearLocation {
                            format,
                            header_offset: header,
                            mz_offset: at,
                        }));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Assign linear addresses to objects. DOS extenders commonly leave the
/// object's `base` field at zero; in that case give each object its own 1 MiB
/// aligned window so objects never overlap and fixup targets are unambiguous.
fn assign_addresses(objects: &mut [LinearObject]) {
    let mut claimed: Vec<(u64, u64)> = objects
        .iter()
        .filter(|object| object.base != 0)
        .map(|object| (u64::from(object.base), u64::from(object.size)))
        .collect();
    claimed.sort_unstable();
    let mut next = 0x0010_0000_u64;
    for object in objects.iter_mut() {
        if object.base != 0 {
            object.address = u64::from(object.base);
            continue;
        }
        let mut candidate = (next + 0xfffff) & !0xfffff;
        loop {
            let end = candidate.saturating_add(u64::from(object.size).max(1));
            if !claimed
                .iter()
                .any(|&(start, stop)| candidate < stop && start < end)
            {
                break;
            }
            candidate = candidate.saturating_add(0x0010_0000);
        }
        object.address = candidate;
        claimed.push((candidate, u64::from(object.size)));
        next = candidate.saturating_add(u64::from(object.size));
    }
}

fn read_objects<R: Read + Seek>(
    source: &mut R,
    header: &LinearHeader,
    header_offset: u64,
) -> Result<Vec<LinearObject>> {
    let table = header_offset + u64::from(header.object_table_offset);
    let mut objects = Vec::with_capacity(header.object_count as usize);
    for number in 1..=header.object_count {
        let mut entry = [0u8; OBJECT_ENTRY_SIZE];
        read_at(
            source,
            table + u64::from(number - 1) * OBJECT_ENTRY_SIZE as u64,
            &mut entry,
        )?;
        objects.push(LinearObject {
            number,
            size: u32_at(&entry, 0),
            base: u32_at(&entry, 4),
            flags: u32_at(&entry, 8),
            page_table_index: u32_at(&entry, 12),
            page_count: u32_at(&entry, 16),
            address: 0,
        });
    }
    assign_addresses(&mut objects);
    Ok(objects)
}

fn read_page_map<R: Read + Seek>(
    source: &mut R,
    header: &LinearHeader,
    header_offset: u64,
    mz_offset: u64,
    length: u64,
    warnings: &mut Vec<String>,
) -> Result<Vec<PageEntry>> {
    let table = header_offset + u64::from(header.page_table_offset);
    let page_size = u64::from(header.page_size);
    // The header's Data Pages offset is relative to the secondary MZ header
    // base for DOS/4G spliced stubs, not to the file start.
    let data_pages = mz_offset.saturating_add(u64::from(header.data_pages_offset));
    let last_page_bytes = if header.format == LinearFormat::Le {
        let declared = u64::from(header.last_page_size_or_shift);
        if declared > 0 && declared <= page_size {
            declared
        } else {
            page_size
        }
    } else {
        page_size
    };
    // For LE, the last physical page in the Data Pages section carries
    // `last_page_bytes` instead of a full page.
    let mut max_le_page = 0_u64;
    if header.format == LinearFormat::Le {
        let entry_size = 4_u64;
        for index in 0..header.page_count as u64 {
            let mut raw = [0u8; 4];
            read_at(source, table + index * entry_size, &mut raw)?;
            max_le_page = max_le_page.max(u64::from(be32_at(&raw, 0) >> 8));
        }
    }
    let mut entries = Vec::with_capacity(header.page_count as usize);
    for index in 0..header.page_count as u64 {
        match header.format {
            LinearFormat::Le => {
                let mut raw = [0u8; 4];
                read_at(source, table + index * 4, &mut raw)?;
                let value = be32_at(&raw, 0);
                let page_number = u64::from(value >> 8);
                let flags = (value & 0xff) as u8;
                let kind = match flags & 7 {
                    0 => PageKind::Legal,
                    1 => PageKind::Iterated,
                    2 => PageKind::Invalid,
                    3 => PageKind::Zero,
                    _ => PageKind::Zero,
                };
                let data_size = if page_number == max_le_page {
                    last_page_bytes
                } else {
                    page_size
                };
                let file_offset = data_pages
                    .saturating_add(page_number.saturating_sub(1).saturating_mul(page_size));
                let valid = page_number == 0 || fits(file_offset, page_size.min(data_size), length);
                entries.push(PageEntry {
                    kind: if valid { kind } else { PageKind::Zero },
                    file_offset,
                    data_size: if valid { data_size } else { 0 },
                });
                if !valid && warnings.len() < MAX_WARNINGS {
                    warnings.push(format!(
                        "LE page {} extends past the end of the file",
                        index + 1
                    ));
                }
            }
            LinearFormat::Lx => {
                let mut raw = [0u8; 8];
                read_at(source, table + index * 8, &mut raw)?;
                let page_offset = u32_at(&raw, 0);
                let data_size = u64::from(u16_at(&raw, 4));
                let flags = u16_at(&raw, 6);
                let kind = match flags & 7 {
                    0 => PageKind::Legal,
                    1 => PageKind::Iterated,
                    2 => PageKind::Invalid,
                    3 => PageKind::Zero,
                    4 => PageKind::Range,
                    _ => PageKind::Zero,
                };
                let file_offset = data_pages
                    .saturating_add(u64::from(page_offset) << header.last_page_size_or_shift);
                let stored = if kind == PageKind::Legal {
                    data_size.min(page_size)
                } else {
                    data_size
                };
                let valid = kind != PageKind::Legal || fits(file_offset, stored, length);
                entries.push(PageEntry {
                    kind: if valid { kind } else { PageKind::Zero },
                    file_offset,
                    data_size: if valid { stored } else { 0 },
                });
                if !valid && warnings.len() < MAX_WARNINGS {
                    warnings.push(format!(
                        "LX page {} extends past the end of the file",
                        index + 1
                    ));
                }
            }
        }
    }
    Ok(entries)
}

/// Decode one LE iterated (run-length encoded) data page into `out`.
fn decode_iterated_page(input: &[u8], out: &mut [u8]) {
    let mut src = 0_usize;
    let mut dst = 0_usize;
    while src < input.len() && dst < out.len() {
        let control = input[src];
        src += 1;
        if control == 0 {
            break;
        }
        if control & 0x80 != 0 {
            let count = usize::from(control & 0x7f);
            let Some(&byte) = input.get(src) else { break };
            src += 1;
            for _ in 0..count {
                if dst >= out.len() {
                    break;
                }
                out[dst] = byte;
                dst += 1;
            }
        } else {
            let count = (control as usize)
                .min(input.len() - src)
                .min(out.len() - dst);
            out[dst..dst + count].copy_from_slice(&input[src..src + count]);
            src += count;
            dst += count;
        }
    }
    out[dst..].fill(0);
}

struct FixupCursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> FixupCursor<'a> {
    fn byte(&mut self) -> Option<u8> {
        let value = *self.bytes.get(self.at)?;
        self.at += 1;
        Some(value)
    }
    fn word(&mut self) -> Option<u16> {
        let bytes = self.bytes.get(self.at..self.at + 2)?;
        self.at += 2;
        Some(u16::from_le_bytes([bytes[0], bytes[1]]))
    }
    fn dword(&mut self) -> Option<u32> {
        let bytes = self.bytes.get(self.at..self.at + 4)?;
        self.at += 4;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

/// Decode all fixup records of one logical page. The `bytes` slice is bounded
/// by the Fixup Page Table's `[begin, end)` range.
fn decode_page_fixups(
    bytes: &[u8],
    page: u32,
    page_size: u32,
    objects: &[LinearObject],
    warnings: &mut Vec<String>,
) -> Vec<LinearFixup> {
    let mut fixups = Vec::new();
    let mut cursor = FixupCursor { bytes, at: 0 };
    while cursor.at < bytes.len() {
        let Some(source_type_raw) = cursor.byte() else {
            break;
        };
        let Some(target_flags) = cursor.byte() else {
            break;
        };
        let source_type = source_type_raw & SOURCE_MASK;
        let has_source_list = source_type_raw & SOURCE_LIST != 0;
        let mut source_offset = 0_i16;
        let mut source_count = 0_u8;
        let mut source_list = Vec::new();
        if has_source_list {
            let Some(count) = cursor.byte() else { break };
            source_count = count;
        } else {
            let Some(offset) = cursor.word() else { break };
            source_offset = offset as i16;
        }
        let object_number = if target_flags & TARGET_16BIT_OBJECT != 0 {
            let Some(value) = cursor.word() else { break };
            u32::from(value)
        } else {
            let Some(value) = cursor.byte() else { break };
            u32::from(value)
        };
        let target_type = target_flags & TARGET_TYPE_MASK;
        let mut target_offset = 0_u32;
        let mut additive = 0_u32;
        let mut ordinal_index = 0_u32;
        let mut ordinal_number = 0_u32;
        if target_type == TARGET_INTERNAL {
            if source_type != SRC_SELECTOR16 {
                if target_flags & TARGET_32BIT_OFFSET != 0 {
                    let Some(value) = cursor.dword() else { break };
                    target_offset = value;
                } else {
                    let Some(value) = cursor.word() else { break };
                    target_offset = u32::from(value);
                }
            }
            if target_flags & TARGET_ADDITIVE != 0 {
                additive = if target_flags & TARGET_32BIT_ADDITIVE != 0 {
                    let Some(value) = cursor.dword() else { break };
                    value
                } else {
                    let Some(value) = cursor.word() else { break };
                    u32::from(value)
                };
            }
        } else {
            ordinal_index = object_number;
            if target_type != 3 {
                if target_type == 1 && target_flags & TARGET_8BIT_ORDINAL != 0 {
                    let Some(value) = cursor.byte() else { break };
                    ordinal_number = u32::from(value);
                } else if target_flags & TARGET_32BIT_OFFSET != 0 {
                    let Some(value) = cursor.dword() else { break };
                    ordinal_number = value;
                } else {
                    let Some(value) = cursor.word() else { break };
                    ordinal_number = u32::from(value);
                }
            }
            if target_flags & TARGET_ADDITIVE != 0 {
                additive = if target_flags & TARGET_32BIT_ADDITIVE != 0 {
                    let Some(value) = cursor.dword() else { break };
                    value
                } else {
                    let Some(value) = cursor.word() else { break };
                    u32::from(value)
                };
            }
        }
        if has_source_list {
            for _ in 0..source_count {
                let Some(value) = cursor.word() else { break };
                source_list.push(value as i16);
            }
        }
        let page_base = source_page_base(objects, page, page_size);
        let offsets: Vec<i32> = if has_source_list {
            source_list.iter().map(|&value| i32::from(value)).collect()
        } else {
            vec![i32::from(source_offset)]
        };
        let imported = target_type != TARGET_INTERNAL;
        for offset in offsets {
            fixups.push(LinearFixup {
                source_type,
                target_flags,
                page,
                source_offset: offset,
                object_number,
                target_offset,
                additive,
                ordinal_index,
                ordinal_number,
                imported,
                source_address: page_base.map(|base| base.wrapping_add_signed(i64::from(offset))),
            });
        }
        if warnings.len() < MAX_WARNINGS && source_type_raw & SOURCE_ALIAS != 0 {
            warnings.push("LE/LX 16:16 alias fixup flag was ignored".to_owned());
        }
    }
    fixups
}

/// The linear base of the object that owns logical page `page` (1-based).
fn source_page_base(objects: &[LinearObject], page: u32, page_size: u32) -> Option<u64> {
    objects.iter().find_map(|object| {
        (page >= object.page_table_index && page < object.page_table_index + object.page_count)
            .then(|| {
                object.address + u64::from(page - object.page_table_index) * u64::from(page_size)
            })
    })
}

/// Apply one internal fixup to the assembled object buffer.
fn apply_fixup(
    buffer: &mut [u8],
    object: &LinearObject,
    page_size: u32,
    page_in_object: u32,
    fixup: &LinearFixup,
    objects: &[LinearObject],
    warnings: &mut Vec<String>,
) {
    if fixup.imported {
        // Import fixups are resolved by the DOS extender at load time.
        return;
    }
    let Some(target) = usize::try_from(fixup.object_number)
        .ok()
        .and_then(|number| number.checked_sub(1))
        .and_then(|index| objects.get(index))
    else {
        return;
    };
    let target_value = target
        .address
        .wrapping_add(u64::from(fixup.target_offset))
        .wrapping_add(u64::from(fixup.additive));
    let selector = fixup.object_number.saturating_sub(1) as u16;
    let position =
        i64::from(page_in_object) * i64::from(page_size) + i64::from(fixup.source_offset);
    let value: Vec<u8> = match fixup.source_type {
        SRC_BYTE => vec![target_value as u8],
        SRC_SELECTOR16 => selector.to_le_bytes().to_vec(),
        SRC_PTR1616 => {
            let mut bytes = Vec::with_capacity(4);
            bytes.extend_from_slice(&(fixup.target_offset as u16).to_le_bytes());
            bytes.extend_from_slice(&selector.to_le_bytes());
            bytes
        }
        SRC_OFFSET16 => (target_value as u16).to_le_bytes().to_vec(),
        SRC_PTR1632 => {
            let mut bytes = Vec::with_capacity(6);
            bytes.extend_from_slice(&fixup.target_offset.to_le_bytes());
            bytes.extend_from_slice(&selector.to_le_bytes());
            bytes
        }
        SRC_OFFSET32 => (target_value as u32).to_le_bytes().to_vec(),
        SRC_OFFSET32_SELF => {
            let source = object.address.wrapping_add_signed(position).wrapping_add(4);
            (target_value.wrapping_sub(source) as u32)
                .to_le_bytes()
                .to_vec()
        }
        _ => {
            if warnings.len() < MAX_WARNINGS {
                warnings.push(format!(
                    "unsupported LE/LX fixup source type {} at 0x{:x}",
                    fixup.source_type,
                    object.address.wrapping_add_signed(position)
                ));
            }
            return;
        }
    };
    if position >= 0 {
        let start = position as usize;
        let end = start.saturating_add(value.len());
        if let Some(slice) = buffer.get_mut(start..end.min(buffer.len())) {
            let count = slice.len();
            slice.copy_from_slice(&value[..count]);
        }
    }
}

/// Point an imported fixup at its synthetic thunk, when one was made for it.
fn apply_import_fixup(
    buffer: &mut [u8],
    object: &LinearObject,
    page_size: u32,
    page_in_object: u32,
    fixup: &LinearFixup,
    thunks: &BTreeMap<(u32, u8, u32), u64>,
) {
    if !fixup.imported {
        return;
    }
    let key = (
        fixup.ordinal_index,
        fixup.target_flags & TARGET_TYPE_MASK,
        fixup.ordinal_number,
    );
    let Some(&thunk) = thunks.get(&key) else {
        return;
    };
    let Ok(thunk32) = u32::try_from(thunk) else {
        return;
    };
    let position =
        i64::from(page_in_object) * i64::from(page_size) + i64::from(fixup.source_offset);
    let Ok(start) = usize::try_from(position) else {
        return;
    };
    let patch = match fixup.source_type {
        SRC_OFFSET32 => thunk32.to_le_bytes(),
        SRC_OFFSET32_SELF => {
            let source = object.address.wrapping_add_signed(position).wrapping_add(4) as u32;
            thunk32.wrapping_sub(source).to_le_bytes()
        }
        _ => return,
    };
    if let Some(slot) = buffer.get_mut(start..start + patch.len()) {
        slot.copy_from_slice(&patch);
    }
}

fn read_bounded<R: Read + Seek>(
    source: &mut R,
    offset: u64,
    len: u64,
    file_length: u64,
    limit: u64,
) -> Result<Vec<u8>> {
    ensure!(len <= limit, "LE/LX table exceeds the inspection limit");
    ensure!(
        fits(offset, len, file_length),
        "LE/LX table extends past the end of the file"
    );
    let mut bytes = vec![0_u8; len as usize];
    if !bytes.is_empty() {
        read_at(source, offset, &mut bytes)?;
    }
    Ok(bytes)
}

/// A length-prefixed printable ASCII string (Pascal-style), returning the
/// value and the offset just after it.
fn pascal_string(bytes: &[u8], at: usize) -> Option<(String, usize)> {
    let len = usize::from(*bytes.get(at)?);
    if len == 0 {
        return None;
    }
    let raw = bytes.get(at + 1..at + 1 + len)?;
    if !raw.iter().all(|byte| (0x20..=0x7e).contains(byte)) {
        return None;
    }
    Some((String::from_utf8_lossy(raw).into_owned(), at + 1 + len))
}

/// Resident and Non-Resident Name Tables: `[len:1][name:len][ordinal:2]`
/// records terminated by a zero length. Ordinal 0 names the module itself;
/// the others name Entry Table ordinals.
fn parse_name_table(bytes: &[u8]) -> (Option<String>, BTreeMap<u16, String>) {
    let mut at = 0;
    let mut module_name = None;
    let mut names = BTreeMap::new();
    while let Some((name, next)) = pascal_string(bytes, at) {
        let Some(raw) = bytes.get(next..next + 2) else {
            break;
        };
        let ordinal = u16::from_le_bytes([raw[0], raw[1]]);
        at = next + 2;
        if ordinal == 0 {
            module_name = Some(name);
        } else {
            names.insert(ordinal, name);
        }
    }
    (module_name, names)
}

fn read_name_tables<R: Read + Seek>(
    source: &mut R,
    header: &LinearHeader,
    header_offset: u64,
    mz_offset: u64,
    length: u64,
) -> (Option<String>, BTreeMap<u16, String>) {
    let mut names = BTreeMap::new();
    let mut module_name = None;
    // The OS/2 spec calls e32_nrestab file-relative, while Ghidra's LX
    // loader treats it as header-relative. Try both and keep the parse that
    // yields plausible names.
    if header.nonresident_name_table_length > 0 {
        let len = u64::from(header.nonresident_name_table_length).min(MAX_NAME_BYTES);
        for base in [
            header_offset + u64::from(header.nonresident_name_table_offset),
            u64::from(header.nonresident_name_table_offset),
        ] {
            if let Ok(bytes) = read_bounded(source, base, len, length, MAX_NAME_BYTES) {
                let (found_module, found_names) = parse_name_table(&bytes);
                if !found_names.is_empty() || found_module.is_some() {
                    module_name = found_module.or(module_name);
                    names.extend(found_names);
                    break;
                }
            }
        }
    }
    if header.resident_name_table_offset > 0 {
        let start = header_offset + u64::from(header.resident_name_table_offset);
        let end = [header.entry_table_offset, header.fixup_page_table_offset]
            .into_iter()
            .map(|offset| header_offset + u64::from(offset))
            .chain(std::iter::once(
                mz_offset.saturating_add(u64::from(header.data_pages_offset)),
            ))
            .filter(|&candidate| candidate > start)
            .min()
            .unwrap_or(length)
            .min(length);
        if end > start {
            let len = (end - start).min(MAX_NAME_BYTES);
            if let Ok(bytes) = read_bounded(source, start, len, length, MAX_NAME_BYTES) {
                let (found_module, found_names) = parse_name_table(&bytes);
                module_name = module_name.or(found_module);
                names.extend(found_names);
            }
        }
    }
    (module_name, names)
}

fn read_import_tables<R: Read + Seek>(
    source: &mut R,
    header: &LinearHeader,
    header_offset: u64,
    mz_offset: u64,
    length: u64,
    warnings: &mut Vec<String>,
) -> (Vec<String>, Vec<u8>) {
    let data_pages = mz_offset.saturating_add(u64::from(header.data_pages_offset));
    let mut module_names = Vec::new();
    if header.import_module_name_table_offset > 0 && header.import_module_name_count > 0 {
        let count = header.import_module_name_count.min(MAX_IMPORT_MODULES);
        let start = header_offset + u64::from(header.import_module_name_table_offset);
        let available = length.saturating_sub(start).min(MAX_NAME_BYTES);
        let len = if data_pages > start {
            available.min(data_pages - start)
        } else {
            available
        };
        match read_bounded(source, start, len, length, MAX_NAME_BYTES) {
            Ok(bytes) => {
                let mut at = 0;
                for _ in 0..count {
                    let Some((name, next)) = pascal_string(&bytes, at) else {
                        break;
                    };
                    module_names.push(name);
                    at = next;
                }
            }
            Err(_) if warnings.len() < MAX_WARNINGS => {
                warnings.push("LE/LX import module name table is out of bounds".to_owned());
            }
            Err(_) => {}
        }
    }
    let mut procedure_names = Vec::new();
    if header.import_procedure_name_table_offset > 0 {
        let start = header_offset + u64::from(header.import_procedure_name_table_offset);
        let available = length.saturating_sub(start).min(MAX_NAME_BYTES);
        let len = if data_pages > start {
            available.min(data_pages - start)
        } else {
            let section_end = u64::from(header.fixup_section_size)
                .saturating_sub(u64::from(header.import_procedure_name_table_offset));
            if section_end > 0 {
                available.min(section_end)
            } else {
                available
            }
        };
        match read_bounded(source, start, len, length, MAX_NAME_BYTES) {
            Ok(bytes) => procedure_names = bytes,
            Err(_) if warnings.len() < MAX_WARNINGS => {
                warnings.push("LE/LX import procedure name table is out of bounds".to_owned());
            }
            Err(_) => {}
        }
    }
    (module_names, procedure_names)
}

fn read_entry_table<R: Read + Seek>(
    source: &mut R,
    header: &LinearHeader,
    header_offset: u64,
    length: u64,
    objects: &[LinearObject],
    names: &BTreeMap<u16, String>,
) -> Vec<LeEntry> {
    if header.entry_table_offset == 0 {
        return Vec::new();
    }
    let start = header_offset + u64::from(header.entry_table_offset);
    let mut end = length;
    for offset in [
        header.directives_table_offset,
        header.fixup_page_table_offset,
    ] {
        if offset > header.entry_table_offset {
            end = end.min(header_offset + u64::from(offset));
        }
    }
    let Ok(bytes) = read_bounded(
        source,
        start,
        end.saturating_sub(start).min(MAX_ENTRY_BYTES),
        length,
        MAX_ENTRY_BYTES,
    ) else {
        return Vec::new();
    };
    let mut at = 0;
    let mut ordinal = 1_u32;
    let mut entries = Vec::new();
    while at < bytes.len() {
        let count = usize::from(bytes[at]);
        at += 1;
        if count == 0 {
            break;
        }
        let Some(&bundle_type) = bytes.get(at) else {
            break;
        };
        at += 1;
        if bundle_type == 0 {
            // An empty bundle reserves ordinals without any payload.
            ordinal = ordinal.saturating_add(count as u32);
            continue;
        }
        let Some(raw) = bytes.get(at..at + 2) else {
            break;
        };
        let object_number = u16::from_le_bytes([raw[0], raw[1]]);
        at += 2;
        for _ in 0..count {
            let Some(&flags) = bytes.get(at) else {
                return entries;
            };
            at += 1;
            let (offset, payload) = match bundle_type {
                1 => {
                    let Some(raw) = bytes.get(at..at + 2) else {
                        return entries;
                    };
                    (u32::from(u16::from_le_bytes([raw[0], raw[1]])), 2)
                }
                2 => {
                    let Some(raw) = bytes.get(at..at + 4) else {
                        return entries;
                    };
                    (u32::from(u16::from_le_bytes([raw[0], raw[1]])), 4)
                }
                3 => {
                    let Some(raw) = bytes.get(at..at + 4) else {
                        return entries;
                    };
                    (u32_at(raw, 0), 4)
                }
                4 => {
                    // Forwarded entry: module ordinal u16 + value u32.
                    let Some(raw) = bytes.get(at..at + 6) else {
                        return entries;
                    };
                    (u32_at(&raw[2..6], 0), 6)
                }
                _ => return entries,
            };
            at += payload;
            let name = u16::try_from(ordinal)
                .ok()
                .and_then(|ord| names.get(&ord).cloned());
            let address = (bundle_type == 3)
                .then(|| {
                    usize::from(object_number)
                        .checked_sub(1)
                        .and_then(|index| objects.get(index))
                        .filter(|object| u64::from(offset) < u64::from(object.size))
                        .map(|object| object.address + u64::from(offset))
                })
                .flatten();
            entries.push(LeEntry {
                ordinal,
                object_number,
                offset,
                flags,
                exported: flags & 0x01 != 0,
                address,
                name,
            });
            ordinal += 1;
        }
    }
    entries
}

/// Recover names from the LE/LX name, entry and import tables, resolving
/// import fixups to their module and procedure names.
fn read_symbols<R: Read + Seek>(
    source: &mut R,
    header: &LinearHeader,
    header_offset: u64,
    mz_offset: u64,
    length: u64,
    objects: &[LinearObject],
    fixups: &[LinearFixup],
    thunk_targets: &BTreeMap<(u32, u8, u32), u64>,
    warnings: &mut Vec<String>,
) -> LeSymbols {
    let (module_name, names) = read_name_tables(source, header, header_offset, mz_offset, length);
    let entries = read_entry_table(source, header, header_offset, length, objects, &names);
    let (module_names, procedure_names) =
        read_import_tables(source, header, header_offset, mz_offset, length, warnings);
    let mut imports = Vec::new();
    let mut import_slots = BTreeMap::new();
    let mut thunks = BTreeMap::new();
    for fixup in fixups {
        if !fixup.imported {
            continue;
        }
        let target_type = fixup.target_flags & TARGET_TYPE_MASK;
        if !matches!(
            target_type,
            TARGET_IMPORT_ORDINAL | TARGET_IMPORT_NAME | TARGET_IMPORT_ENTRY
        ) {
            continue;
        }
        let Some(address) = fixup.source_address else {
            continue;
        };
        let module = usize::try_from(fixup.ordinal_index)
            .ok()
            .and_then(|index| index.checked_sub(1))
            .and_then(|index| module_names.get(index))
            .cloned();
        let procedure = (target_type == TARGET_IMPORT_NAME)
            .then(|| {
                pascal_string(&procedure_names, fixup.ordinal_number as usize).map(|(name, _)| name)
            })
            .flatten();
        let by_name = procedure.is_some();
        let display_name = match (&module, &procedure) {
            (Some(module), Some(procedure)) => format!("{module}!{procedure}"),
            (_, Some(procedure)) => procedure.clone(),
            (Some(module), None) if target_type == TARGET_IMPORT_ENTRY => module.clone(),
            (Some(module), None) => format!("{module}!Ordinal_{}", fixup.ordinal_number),
            (None, None) if target_type == TARGET_IMPORT_ENTRY => {
                format!("module_{}", fixup.ordinal_index)
            }
            (None, None) => format!(
                "module_{}!Ordinal_{}",
                fixup.ordinal_index, fixup.ordinal_number
            ),
        };
        imports.push(LeImport {
            source_address: address,
            module_ordinal: fixup.ordinal_index,
            module: module.clone(),
            procedure: procedure.clone(),
            by_name,
            display_name,
        });
        let slot_name = procedure.unwrap_or_else(|| format!("Ordinal_{}", fixup.ordinal_number));
        let key = (fixup.ordinal_index, target_type, fixup.ordinal_number);
        if let Some(&thunk) = thunk_targets.get(&key) {
            thunks.insert(thunk, (slot_name, module));
        } else if !address_in_code(objects, address) {
            import_slots.insert(address, (slot_name, module));
        }
    }
    let mut entry_names = BTreeMap::new();
    for entry in &entries {
        if let (Some(address), Some(name)) = (entry.address, &entry.name) {
            entry_names.insert(address, (name.clone(), entry.exported));
        }
    }
    LeSymbols {
        module_name,
        entries,
        imports,
        import_slots,
        thunks,
        entry_names,
    }
}

/// Whether a linear address falls in an object with execute permission.
fn address_in_code(objects: &[LinearObject], address: u64) -> bool {
    objects.iter().any(|object| {
        address >= object.address
            && address < object.address.saturating_add(u64::from(object.size))
            && object.flags & OBJ_EXECUTABLE != 0
    })
}

/// Detect and load an LE/LX image, returning the laid-out image and the
/// original source length (where the overlay should be appended).
pub fn load_overlay<R: Read + Seek>(source: &mut R) -> Result<Option<(LinearImage, u64)>> {
    if probe(source)?.is_none() {
        return Ok(None);
    }
    let length = source.seek(SeekFrom::End(0))?;
    let image = load(source)?;
    Ok(Some((image, length)))
}

/// Parse an LE/LX image, reconstruct its objects with relocations applied and
/// return the laid-out overlay and image layout.
pub fn load<R: Read + Seek>(source: &mut R) -> Result<LinearImage> {
    let length = source.seek(SeekFrom::End(0))?;
    let at = locate(source)?.context("not an LE or LX executable")?;
    let (format, header_offset, mz_offset) = (at.format, at.header_offset, at.mz_offset);
    let header = read_header(source, header_offset, length)?;
    let objects = read_objects(source, &header, header_offset)?;
    let mut warnings = Vec::new();
    let pages = read_page_map(
        source,
        &header,
        header_offset,
        mz_offset,
        length,
        &mut warnings,
    )?;
    let page_size = u64::from(header.page_size);

    let fixup_table_offset = header_offset + u64::from(header.fixup_page_table_offset);
    let mut fixup_table = Vec::with_capacity(header.page_count as usize + 1);
    let mut fixup_bounds = [0u8; 4];
    for index in 0..=header.page_count as u64 {
        read_at(source, fixup_table_offset + index * 4, &mut fixup_bounds)?;
        fixup_table.push(u32::from_le_bytes(fixup_bounds));
    }
    let fixup_records_offset = header_offset + u64::from(header.fixup_record_table_offset);
    let mut all_fixups = Vec::new();
    for page in 1..=header.page_count {
        let begin = u64::from(fixup_table[page as usize - 1]);
        let end = u64::from(fixup_table[page as usize]);
        ensure!(
            begin <= end && fits(fixup_records_offset + begin, end - begin, length),
            "LE/LX fixup range for page {page} is out of bounds"
        );
        ensure!(
            end - begin <= MAX_FIXUP_BYTES,
            "LE/LX fixup range for page {page} is too large"
        );
        let mut bytes = vec![0_u8; (end - begin) as usize];
        if !bytes.is_empty() {
            read_at(source, fixup_records_offset + begin, &mut bytes)?;
        }
        all_fixups.extend(decode_page_fixups(
            &bytes,
            page,
            header.page_size,
            &objects,
            &mut warnings,
        ));
    }

    // Import fixups that patch an address into the image (`offset32` or
    // self-relative) are redirected to synthetic import thunks appended after
    // the objects, so calls and pointers to an import have a named target.
    let mut import_keys: Vec<(u32, u8, u32)> = Vec::new();
    for fixup in &all_fixups {
        if !fixup.imported
            || fixup.source_address.is_none()
            || !matches!(fixup.source_type, SRC_OFFSET32 | SRC_OFFSET32_SELF)
        {
            continue;
        }
        let key = (
            fixup.ordinal_index,
            fixup.target_flags & TARGET_TYPE_MASK,
            fixup.ordinal_number,
        );
        if !import_keys.contains(&key) {
            import_keys.push(key);
        }
    }
    import_keys.sort_unstable();
    import_keys.dedup();
    let thunk_base = {
        let end = objects
            .iter()
            .map(|object| object.address.saturating_add(u64::from(object.size)))
            .max()
            .unwrap_or(0);
        let aligned = (end + 0xfff) & !0xfff;
        (aligned.saturating_add(import_keys.len() as u64 * THUNK_SIZE) <= u64::from(u32::MAX))
            .then_some(aligned)
    };
    let mut thunk_targets: BTreeMap<(u32, u8, u32), u64> = BTreeMap::new();
    if let Some(base) = thunk_base {
        for (index, key) in import_keys.iter().enumerate() {
            thunk_targets.insert(*key, base + index as u64 * THUNK_SIZE);
        }
    }

    // Lay out each object's bytes in the overlay.
    let mut overlay = Vec::new();
    let mut segments = Vec::with_capacity(objects.len());
    let mut total_bytes = 0_u64;
    for object in &objects {
        let size = u64::from(object.size);
        ensure!(
            total_bytes.saturating_add(size) <= MAX_MAPPED_BYTES,
            "LE/LX mapped objects exceed the 256 MiB inspection limit"
        );
        let padding = (16 - (overlay.len() % 16)) % 16;
        overlay.resize(overlay.len() + padding, 0);
        let mut buffer = vec![0_u8; size as usize];
        for i in 0..object.page_count as u64 {
            let page_number = object.page_table_index as u64 + i;
            let Some(page) = usize::try_from(page_number)
                .ok()
                .and_then(|number| number.checked_sub(1))
                .and_then(|index| pages.get(index))
            else {
                continue;
            };
            if page.kind == PageKind::Legal || page.kind == PageKind::Iterated {
                let read_size = page.data_size.min(page_size);
                let mut stored = Vec::new();
                let available = length.saturating_sub(page.file_offset).min(read_size);
                if available > 0 {
                    stored.resize(available as usize, 0);
                    read_at(source, page.file_offset, &mut stored)?;
                }
                let mut page_bytes = vec![0_u8; page_size as usize];
                if page.kind == PageKind::Iterated {
                    decode_iterated_page(&stored, &mut page_bytes);
                } else {
                    let count = stored.len().min(page_bytes.len());
                    page_bytes[..count].copy_from_slice(&stored[..count]);
                }
                let dest = (i * page_size) as usize;
                let count = page_bytes.len().min(buffer.len().saturating_sub(dest));
                if count > 0 {
                    buffer[dest..dest + count].copy_from_slice(&page_bytes[..count]);
                }
            } else if page.kind == PageKind::Range && warnings.len() < MAX_WARNINGS {
                warnings.push(format!(
                    "LE/LX range page {page_number} was left zero-filled"
                ));
            }
        }
        // Apply this object's fixups (keyed by logical page number).
        let fixups_by_page: Vec<&LinearFixup> = all_fixups
            .iter()
            .filter(|fixup| {
                fixup.page >= object.page_table_index
                    && fixup.page < object.page_table_index + object.page_count
            })
            .collect();
        for fixup in fixups_by_page {
            let page_in_object = fixup.page - object.page_table_index;
            apply_fixup(
                &mut buffer,
                object,
                header.page_size,
                page_in_object,
                fixup,
                &objects,
                &mut warnings,
            );
            apply_import_fixup(
                &mut buffer,
                object,
                header.page_size,
                page_in_object,
                fixup,
                &thunk_targets,
            );
        }
        let overlay_offset = overlay.len() as u64;
        overlay.extend_from_slice(&buffer);
        total_bytes += size;
        segments.push(Segment {
            name: Some(format!(
                "object {} ({})",
                object.number,
                object.permissions()
            )),
            address: object.address,
            memory_size: size,
            file_offset: length.saturating_add(overlay_offset),
            file_size: size,
            readable: true,
            writable: object.flags & OBJ_WRITEABLE != 0,
            executable: object.flags & OBJ_EXECUTABLE != 0,
        });
    }
    if let Some(base) = thunk_base
        && !thunk_targets.is_empty()
    {
        let padding = (16 - (overlay.len() % 16)) % 16;
        overlay.resize(overlay.len() + padding, 0);
        let offset = overlay.len() as u64;
        let size = thunk_targets.len() as u64 * THUNK_SIZE;
        let start = overlay.len();
        overlay.resize(start + size as usize, 0x90);
        for index in 0..thunk_targets.len() {
            overlay[start + index * THUNK_SIZE as usize] = 0xc3;
        }
        segments.push(Segment {
            name: Some("import thunks (r-x)".to_owned()),
            address: base,
            memory_size: size,
            file_offset: length.saturating_add(offset),
            file_size: size,
            readable: true,
            writable: false,
            executable: true,
        });
    }
    let symbols = read_symbols(
        source,
        &header,
        header_offset,
        mz_offset,
        length,
        &objects,
        &all_fixups,
        &thunk_targets,
        &mut warnings,
    );
    let entry = objects
        .iter()
        .find(|object| object.number == header.entry_object)
        .filter(|object| u64::from(header.entry_offset) < u64::from(object.size))
        .map(|object| object.address + u64::from(header.entry_offset));
    let info = ImageInfo {
        format: header.format.name().to_owned(),
        architecture: ARCHITECTURE.to_owned(),
        entry,
        segments,
        cli_directory: None,
        encryption: None,
        architecture_variant: None,
        armv7_macho_entry: None,
    };
    if warnings.is_empty() {
        warnings.push(
            "LE/LX pages and relocations were reconstructed into a flat 32-bit address space; \
             import fixups are resolved by the DOS extender at run time, and functions use the \
             Open Watcom register convention (EAX, EDX, EBX, ECX)"
                .to_owned(),
        );
    }
    Ok(LinearImage {
        format,
        info,
        overlay: Arc::from(overlay),
        header,
        objects,
        fixups: all_fixups,
        symbols,
        warnings,
    })
}

#[cfg(test)]
#[path = "le_tests.rs"]
mod tests;
