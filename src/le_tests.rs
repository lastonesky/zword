use std::path::Path;
use std::sync::Arc;

use crate::analysis::{InstructionSet, Limits};
use crate::image::Image;
use crate::le::LinearFormat;

const PAGE_SIZE: usize = 0x1000;
const LAST_PAGE_SIZE: usize = 0x100;
const HEADER_OFFSET: usize = 0x80;
const HEADER_SIZE: usize = 0xb0;
const FIXUP_RECORDS_SIZE: usize = 18;

fn put_word(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_dword(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// A small DOS/4GW-style LE or LX image with two objects whose physical data
/// pages are swapped, two internal fixups (absolute and self-relative), and a
/// known entry point. `stub` controls whether an MZ stub precedes the header.
fn sample_with(format: LinearFormat, stub: bool) -> Vec<u8> {
    let header = if stub { HEADER_OFFSET } else { 0 };
    let data_pages = header + HEADER_SIZE + 2 * 24 + 16 + 12 + FIXUP_RECORDS_SIZE;
    let data_pages = (data_pages + 0xff) & !0xff;
    let object_table = header + HEADER_SIZE;
    let page_map = object_table + 2 * 24;
    let fixup_page = page_map + 16;
    let fixup_record = fixup_page + 12;
    let mut bytes = vec![0_u8; data_pages + PAGE_SIZE + LAST_PAGE_SIZE];
    if stub {
        bytes[0..2].copy_from_slice(b"MZ");
        // e_cblp, e_cp: MZ stub is one 512-byte paragraph.
        put_word(&mut bytes, 0x02, 0);
        put_word(&mut bytes, 0x04, 1);
        put_word(&mut bytes, 0x18, 0x40); // e_lfarlc
        put_dword(&mut bytes, 0x3c, header as u32);
    }

    bytes[header..header + 2].copy_from_slice(match format {
        LinearFormat::Le => b"LE",
        LinearFormat::Lx => b"LX",
    });
    put_word(&mut bytes, header + 0x08, 2); // i386
    put_word(
        &mut bytes,
        header + 0x0a,
        if format == LinearFormat::Le { 3 } else { 1 },
    );
    put_dword(&mut bytes, header + 0x14, 2); // page count
    put_dword(&mut bytes, header + 0x18, 1); // entry object
    put_dword(&mut bytes, header + 0x1c, 0); // entry offset
    put_dword(&mut bytes, header + 0x20, 2); // stack object
    put_dword(&mut bytes, header + 0x24, 0x80); // stack offset
    put_dword(&mut bytes, header + 0x28, PAGE_SIZE as u32);
    put_dword(
        &mut bytes,
        header + 0x2c,
        if format == LinearFormat::Le {
            LAST_PAGE_SIZE as u32
        } else {
            12 // page offset shift
        },
    );
    put_dword(&mut bytes, header + 0x30, 12 + FIXUP_RECORDS_SIZE as u32);
    put_dword(&mut bytes, header + 0x40, HEADER_SIZE as u32); // object table
    put_dword(&mut bytes, header + 0x44, 2); // object count
    put_dword(&mut bytes, header + 0x48, (page_map - header) as u32);
    put_dword(&mut bytes, header + 0x68, (fixup_page - header) as u32);
    put_dword(&mut bytes, header + 0x6c, (fixup_record - header) as u32);
    put_dword(&mut bytes, header + 0x80, data_pages as u32);
    put_dword(&mut bytes, header + 0x84, 2);

    // Object 1: code, 0x100 bytes, R|X, logical page 1.
    put_dword(&mut bytes, object_table, LAST_PAGE_SIZE as u32);
    put_dword(&mut bytes, object_table + 4, 0);
    put_dword(&mut bytes, object_table + 8, 0x0005);
    put_dword(&mut bytes, object_table + 12, 1);
    put_dword(&mut bytes, object_table + 16, 1);
    // Object 2: data, 0x1000 bytes, R|W, logical page 2.
    let obj2 = object_table + 24;
    put_dword(&mut bytes, obj2, PAGE_SIZE as u32);
    put_dword(&mut bytes, obj2 + 4, 0);
    put_dword(&mut bytes, obj2 + 8, 0x0003);
    put_dword(&mut bytes, obj2 + 12, 2);
    put_dword(&mut bytes, obj2 + 16, 1);

    match format {
        LinearFormat::Le => {
            // LE page map entries are big-endian: 24-bit 1-based physical page
            // number and an 8-bit flags byte. Logical page 1 lives on physical
            // page 2; logical page 2 on page 1.
            bytes[page_map..page_map + 4].copy_from_slice(&0x0000_0200_u32.to_be_bytes());
            bytes[page_map + 4..page_map + 8].copy_from_slice(&0x0000_0100_u32.to_be_bytes());
        }
        LinearFormat::Lx => {
            put_dword(&mut bytes, page_map, 1); // (1 << 12) + data pages
            put_word(&mut bytes, page_map + 4, LAST_PAGE_SIZE as u16);
            put_dword(&mut bytes, page_map + 8, 0); // data pages + 0
            put_word(&mut bytes, page_map + 12, PAGE_SIZE as u16);
        }
    }

    // Fixup page table: page 1 has 18 bytes of records, page 2 has none.
    put_dword(&mut bytes, fixup_page, 0);
    put_dword(&mut bytes, fixup_page + 4, FIXUP_RECORDS_SIZE as u32);
    put_dword(&mut bytes, fixup_page + 8, FIXUP_RECORDS_SIZE as u32);
    let fixups = [
        // 32-bit absolute offset fixup at mov eax, imm32 -> object 2 + 0x20.
        [0x07, 0x10, 0x01, 0x00, 0x02, 0x20, 0x00, 0x00, 0x00],
        // 32-bit self-relative fixup at call rel32 -> object 2 + 0x40.
        [0x08, 0x10, 0x06, 0x00, 0x02, 0x40, 0x00, 0x00, 0x00],
    ];
    bytes[fixup_record..fixup_record + 9].copy_from_slice(&fixups[0]);
    bytes[fixup_record + 9..fixup_record + 18].copy_from_slice(&fixups[1]);

    // Physical page 1 (data object): recognizable bytes at 0x20 and 0x40.
    bytes[data_pages + 0x20..data_pages + 0x24].copy_from_slice(&0x1122_3344_u32.to_le_bytes());
    bytes[data_pages + 0x40..data_pages + 0x44].copy_from_slice(&0x5566_7788_u32.to_le_bytes());
    // Physical page 2 (code object): mov eax, <fixup>; call <fixup>; ret.
    let code = data_pages + PAGE_SIZE;
    bytes[code..code + 11].copy_from_slice(&[0xb8, 0, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3]);
    bytes
}

fn sample(format: LinearFormat) -> Vec<u8> {
    sample_with(format, true)
}

fn open(format: LinearFormat) -> Image {
    Image::open_snapshot_bytes(Path::new("dos4gw.exe"), Arc::from(sample(format))).unwrap()
}

#[test]
fn probe_recognizes_the_le_header_after_the_mz_stub() {
    let file = sample(LinearFormat::Le);
    let (format, offset) = crate::le::probe(&mut std::io::Cursor::new(&file))
        .unwrap()
        .unwrap();
    assert_eq!(format, LinearFormat::Le);
    assert_eq!(offset, HEADER_OFFSET as u64);
}

#[test]
fn le_objects_are_mapped_and_relocated() {
    let image = open(LinearFormat::Le);
    assert_eq!(image.info.format, crate::le::FORMAT_LE);
    assert_eq!(image.info.architecture, "i386");
    assert_eq!(image.info.entry, Some(0x0010_0000));
    assert_eq!(image.info.segments.len(), 2);
    assert_eq!(image.info.segments[0].address, 0x0010_0000);
    assert_eq!(image.info.segments[0].memory_size, 0x100);
    assert!(image.info.segments[0].executable);
    assert_eq!(image.info.segments[1].address, 0x0020_0000);
    assert!(image.info.segments[1].writable);
    assert!(!image.info.segments[1].executable);

    let code = image.read_code(0x0010_0000, 16).unwrap();
    assert_eq!(code[0], 0xb8);
    assert_eq!(
        u32::from_le_bytes(code[1..5].try_into().unwrap()),
        0x0020_0020
    );
    assert_eq!(code[5], 0xe8);
    assert_eq!(
        u32::from_le_bytes(code[6..10].try_into().unwrap()),
        0x0010_0036
    );
    assert_eq!(code[10], 0xc3);

    // The data object's page came from physical page 1.
    assert_eq!(
        image.read_mapped_bytes(0x0020_0020, 4).unwrap().bytes,
        0x1122_3344_u32.to_le_bytes()
    );
    assert_eq!(
        image.read_mapped_bytes(0x0020_0040, 4).unwrap().bytes,
        0x5566_7788_u32.to_le_bytes()
    );
}

#[test]
fn lx_objects_are_mapped_and_relocated_too() {
    let image = open(LinearFormat::Lx);
    assert_eq!(image.info.format, crate::le::FORMAT_LX);
    assert_eq!(image.info.entry, Some(0x0010_0000));
    let code = image.read_code(0x0010_0000, 16).unwrap();
    assert_eq!(
        u32::from_le_bytes(code[1..5].try_into().unwrap()),
        0x0020_0020
    );
    assert_eq!(
        u32::from_le_bytes(code[6..10].try_into().unwrap()),
        0x0010_0036
    );
}

#[test]
fn the_relocated_entry_decompiles_as_32_bit_x86() {
    let image = open(LinearFormat::Le);
    assert!(matches!(
        InstructionSet::for_image(&image),
        Some(InstructionSet::X86_32)
    ));
    let entry = image.info.entry.unwrap();
    let graph = crate::analysis::analyze_function(
        &image,
        entry,
        Limits {
            max_instructions: 1000,
            max_blocks: 100,
        },
    )
    .unwrap();
    assert_eq!(graph.architecture, "i386");
    let ir = crate::ir::lift_function(&graph);
    let lifted: Vec<_> = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .collect();
    let call = lifted
        .iter()
        .find(|instruction| instruction.address == 0x0010_0005)
        .unwrap();
    assert!(
        matches!(
            call.effects.first(),
            Some(crate::ir::Effect::Call {
                target: crate::ir::ControlTarget::Direct {
                    address: 0x0020_0040,
                }
            })
        ),
        "expected a direct call to the relocated target, got {:?}",
        call.effects
    );
    let output =
        crate::decompile::pipeline::run(&graph, &crate::decompile::pipeline::Context::current());
    assert!(
        output
            .decompilation
            .lines
            .iter()
            .any(|line| line.text.contains("200040")),
        "decompilation did not mention the relocated call target:\n{}",
        output
            .decompilation
            .lines
            .iter()
            .map(|line| line.text.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn artifact_inspection_reports_le_and_no_longer_marks_it_unsupported() {
    let file = sample(LinearFormat::Le);
    let scratch = crate::strings::fixtures::Scratch::new("le");
    let path = crate::strings::fixtures::write(&scratch.0, &file);
    assert_eq!(
        crate::artifact::kind(&path).unwrap(),
        crate::artifact::ArtifactKind::Le
    );
    let info = crate::artifact::inspect(&path, 64).unwrap();
    assert!(info.image_status.is_none(), "{:?}", info.image_status);
    let legacy = info.legacy_executable.unwrap();
    assert_eq!(legacy.status, "decoded");
    assert_eq!(legacy.target_os, Some("dos_4"));
    assert_eq!(legacy.cpu, Some("i386"));
    assert_eq!(legacy.object_count, Some(2));
    let image = info.image.unwrap();
    assert_eq!(image.format, crate::le::FORMAT_LE);
    assert_eq!(image.entry, Some(0x0010_0000));
}

/// An LE sample with a Resident Name Table, an Entry Table export, an Import
/// Module/Procedure Name Table pair and a self-relative call patched through
/// an import fixup naming `KERNEL32!Create`.
fn sample_with_import() -> Vec<u8> {
    let header = HEADER_OFFSET;
    let object_table_rel = 0xb0usize;
    let page_map_rel = object_table_rel + 2 * 24;
    let fixup_page_rel = page_map_rel + 8;
    let fixup_records_rel = fixup_page_rel + 12;
    let fixup_records_size = 9usize;
    let resident_rel = fixup_records_rel + fixup_records_size;
    let module = b"dostest";
    let export = b"WinMain";
    let resident_size = (1 + module.len() + 2) + (1 + export.len() + 2) + 1;
    let entry_rel = resident_rel + resident_size;
    let entry_size = 9usize;
    let import_module_rel = entry_rel + entry_size;
    let library = b"KERNEL32";
    let import_module_size = 1 + library.len();
    let import_proc_rel = import_module_rel + import_module_size;
    let procedure = b"Create";
    let import_proc_size = 1 + procedure.len();
    let directives_rel = import_proc_rel + import_proc_size;
    let fixup_section_size = directives_rel - fixup_page_rel;
    let data_pages = ((header + directives_rel) + 0xff) & !0xff;

    let mut bytes = vec![0_u8; data_pages + PAGE_SIZE + LAST_PAGE_SIZE];
    bytes[0..2].copy_from_slice(b"MZ");
    put_word(&mut bytes, 0x02, 0);
    put_word(&mut bytes, 0x04, 1);
    put_word(&mut bytes, 0x18, 0x40);
    put_dword(&mut bytes, 0x3c, header as u32);

    bytes[header..header + 2].copy_from_slice(b"LE");
    put_word(&mut bytes, header + 0x08, 2); // i386
    put_word(&mut bytes, header + 0x0a, 3); // DOS/4
    put_dword(&mut bytes, header + 0x14, 2); // page count
    put_dword(&mut bytes, header + 0x18, 1); // entry object
    put_dword(&mut bytes, header + 0x1c, 0x10); // entry offset
    put_dword(&mut bytes, header + 0x20, 2); // stack object
    put_dword(&mut bytes, header + 0x24, 0x80); // stack offset
    put_dword(&mut bytes, header + 0x28, PAGE_SIZE as u32);
    put_dword(&mut bytes, header + 0x2c, LAST_PAGE_SIZE as u32);
    put_dword(&mut bytes, header + 0x30, fixup_section_size as u32);
    put_dword(&mut bytes, header + 0x40, object_table_rel as u32);
    put_dword(&mut bytes, header + 0x44, 2);
    put_dword(&mut bytes, header + 0x48, page_map_rel as u32);
    put_dword(&mut bytes, header + 0x58, resident_rel as u32);
    put_dword(&mut bytes, header + 0x5c, entry_rel as u32);
    put_dword(&mut bytes, header + 0x60, directives_rel as u32);
    put_dword(&mut bytes, header + 0x68, fixup_page_rel as u32);
    put_dword(&mut bytes, header + 0x6c, fixup_records_rel as u32);
    put_dword(&mut bytes, header + 0x70, import_module_rel as u32);
    put_dword(&mut bytes, header + 0x74, 1);
    put_dword(&mut bytes, header + 0x78, import_proc_rel as u32);
    put_dword(&mut bytes, header + 0x80, data_pages as u32);
    put_dword(&mut bytes, header + 0x84, 2);

    let object_table = header + object_table_rel;
    put_dword(&mut bytes, object_table, LAST_PAGE_SIZE as u32);
    put_dword(&mut bytes, object_table + 8, 0x0005);
    put_dword(&mut bytes, object_table + 12, 1);
    put_dword(&mut bytes, object_table + 16, 1);
    let obj2 = object_table + 24;
    put_dword(&mut bytes, obj2, PAGE_SIZE as u32);
    put_dword(&mut bytes, obj2 + 8, 0x0003);
    put_dword(&mut bytes, obj2 + 12, 2);
    put_dword(&mut bytes, obj2 + 16, 1);

    let page_map = header + page_map_rel;
    bytes[page_map..page_map + 4].copy_from_slice(&0x0000_0200_u32.to_be_bytes());
    bytes[page_map + 4..page_map + 8].copy_from_slice(&0x0000_0100_u32.to_be_bytes());

    let fixup_page = header + fixup_page_rel;
    put_dword(&mut bytes, fixup_page, 0);
    put_dword(&mut bytes, fixup_page + 4, fixup_records_size as u32);
    put_dword(&mut bytes, fixup_page + 8, fixup_records_size as u32);
    let fixup_record = header + fixup_records_rel;
    bytes[fixup_record..fixup_record + 9]
        .copy_from_slice(&[0x08, 0x12, 0x16, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00]);

    let resident = header + resident_rel;
    bytes[resident] = module.len() as u8;
    bytes[resident + 1..resident + 1 + module.len()].copy_from_slice(module);
    let ordinal = resident + 1 + module.len();
    put_word(&mut bytes, ordinal, 0);
    let export_at = ordinal + 2;
    bytes[export_at] = export.len() as u8;
    bytes[export_at + 1..export_at + 1 + export.len()].copy_from_slice(export);
    let export_ordinal = export_at + 1 + export.len();
    put_word(&mut bytes, export_ordinal, 1);
    bytes[export_ordinal + 2] = 0;

    let entry = header + entry_rel;
    bytes[entry..entry + 9].copy_from_slice(&[1, 3, 1, 0, 0x01, 0x10, 0x00, 0x00, 0x00]);

    let import_module = header + import_module_rel;
    bytes[import_module] = library.len() as u8;
    bytes[import_module + 1..import_module + 1 + library.len()].copy_from_slice(library);
    let import_proc = header + import_proc_rel;
    bytes[import_proc] = procedure.len() as u8;
    bytes[import_proc + 1..import_proc + 1 + procedure.len()].copy_from_slice(procedure);

    // Physical page 2 (code object): at +0x10 `mov eax, 5`, `call` with a
    // self-relative import fixup on its displacement, `ret`.
    let code = data_pages + PAGE_SIZE + 0x10;
    bytes[code..code + 11].copy_from_slice(&[0xb8, 5, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3]);
    bytes
}

#[test]
fn le_symbols_name_imports_calls_and_entries() {
    let file = sample_with_import();
    let scratch = crate::strings::fixtures::Scratch::new("le_symbols");
    let path = crate::strings::fixtures::write(&scratch.0, &file);
    let image = Image::open(&path).unwrap();
    let symbols = image.le_symbols().expect("LE symbols");
    assert_eq!(symbols.module_name.as_deref(), Some("dostest"));
    assert_eq!(symbols.entries.len(), 1);
    let entry = &symbols.entries[0];
    assert_eq!(entry.ordinal, 1);
    assert_eq!(entry.name.as_deref(), Some("WinMain"));
    assert!(entry.exported);
    assert_eq!(entry.address, Some(0x0010_0010));
    assert_eq!(symbols.imports.len(), 1);
    let import = &symbols.imports[0];
    assert_eq!(import.module.as_deref(), Some("KERNEL32"));
    assert_eq!(import.procedure.as_deref(), Some("Create"));
    assert!(import.by_name);
    assert_eq!(import.display_name, "KERNEL32!Create");
    assert_eq!(import.source_address, 0x0010_0016);
    assert_eq!(symbols.thunks.len(), 1);
    let (&thunk, (name, module)) = symbols.thunks.iter().next().unwrap();
    assert!(name == "Create");
    assert_eq!(module.as_deref(), Some("KERNEL32"));
    assert_eq!(thunk, 0x0020_1000);
    assert_eq!(image.info.segments.len(), 3);
    assert_eq!(image.info.segments[2].address, thunk);
    assert!(image.info.segments[2].executable);
    let code = image.read_code(0x0010_0010, 11).unwrap();
    assert_eq!(code[5], 0xe8);
    let target =
        0x0010_0015_u64 + 5 + i64::from(i32::from_le_bytes(code[6..10].try_into().unwrap())) as u64;
    assert_eq!(target, thunk, "call was not redirected to its import thunk");
}

#[test]
fn le_entry_decompiles_with_its_name_and_import() {
    let file = sample_with_import();
    let image = Image::open_snapshot_bytes(Path::new("dos4gw.exe"), Arc::from(file)).unwrap();
    let graph = crate::analysis::analyze_function(
        &image,
        0x0010_0010,
        Limits {
            max_instructions: 1000,
            max_blocks: 100,
        },
    )
    .unwrap();
    let names = crate::decompile::callees::CalleeNames::build(&image, None);
    let output = crate::decompile::pipeline::run_with(
        &graph,
        &crate::decompile::pipeline::Context::current(),
        &names,
    );
    let text = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("WinMain"), "entry name missing:\n{text}");
    assert!(text.contains("Create"), "import name missing:\n{text}");
}

#[test]
fn unbound_le_without_an_mz_stub_is_recognized() {
    let file = sample_with(LinearFormat::Le, false);
    assert_eq!(
        crate::le::probe(&mut std::io::Cursor::new(&file)).unwrap(),
        Some((LinearFormat::Le, 0))
    );
    let image = Image::open_snapshot_bytes(Path::new("unbound.le"), Arc::from(file)).unwrap();
    assert_eq!(image.info.format, crate::le::FORMAT_LE);
    assert_eq!(image.info.entry, Some(0x0010_0000));
    let code = image.read_code(0x0010_0000, 16).unwrap();
    assert_eq!(
        u32::from_le_bytes(code[1..5].try_into().unwrap()),
        0x0020_0020
    );
}
