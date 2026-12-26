//! The Squashfs 4.0 container: a deterministic writer and a reader.
//!
//! The writer emits a stored-chunks filesystem: every metadata chunk and
//! every data block is stored uncompressed, the inode and directory streams
//! are sliced into full 8192-byte chunks with straddling inodes allowed, and
//! every directory is written as the extended LDIR inode, which the Linux
//! kernel has read since 4.13 and which removes the 64 KiB directory size
//! limit of the legacy DIR inode. The image carries no creator tie: the
//! creation time and every modification time is zero and the single id table
//! entry maps index zero to uid zero. The reader exists so the product can
//! verify an image it wrote and the test harnesses can round-trip one,
//! without spawning an external mksquashfs or unsquashfs.

/// The filesystem block size: 128 KiB, comfortably under the 1 MiB format
/// maximum and above every page size the kernel supports.
pub const BLOCK_SIZE: u32 = 131072;

const BLOCK_LOG: u16 = 17;
const MAGIC: [u8; 4] = *b"hsqs";
const SQUASHFS_MAJOR: u16 = 4;
const SQUASHFS_MINOR: u16 = 0;
const METADATA_SIZE: usize = 8192;
/// No-inode, no-data and no-fragment compression flags plus the duplicate
/// and export flags: the exact set mksquashfs writes for a stored image.
const FLAGS: u16 = 0x00cb;
const ZLIB_ID: u16 = 1;
const DIR_TYPE: u16 = 1;
const REG_TYPE: u16 = 2;
const SYMLINK_TYPE: u16 = 3;
const LDIR_TYPE: u16 = 8;
const REG_SIZE: usize = 32;
const SYMLINK_SIZE: usize = 24;
const LDIR_SIZE: usize = 40;
/// The largest entry count one directory group may carry.
const DIR_COUNT_MAX: usize = 256;
/// The inode lookup table stores one u64 per inode inside 8192-byte chunks.
const LOOKUP_ENTRIES: usize = METADATA_SIZE / 8;
/// The largest component name a dire size field can carry.
const NAME_MAX: usize = 255;
/// The kernel rejects a symlink larger than a page.
const SYMLINK_TARGET_MAX: usize = 4096;
const INVALID_FRAG: u32 = 0xffff_ffff;
const INVALID_XATTR: u32 = 0xffff_ffff;
/// A data block stored without compression sets this bit in its length.
const UNCOMPRESSED_BLOCK_BIT: u32 = 1 << 24;
/// A metadata chunk stored without compression sets this bit in its header.
const STORED_CHUNK_BIT: u16 = 1 << 15;
/// The permission bits the on-disk mode field carries; the kernel ORs the
/// file-type bits back in and rejects a stored mode that already has them.
const PERMISSION_MASK: u32 = 0o7777;
const IMPLICIT_DIR_MODE: u32 = 0o755;
/// The index check slack the kernel allows between two lookup or id chunks.
const CHUNK_SPREAD: u64 = (METADATA_SIZE + 2) as u64;

/// One image member, as the squashfs kind carries it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SquashKind {
    File,
    Dir,
    Symlink,
}

impl SquashKind {
    fn on_disk(self) -> u16 {
        match self {
            SquashKind::File => REG_TYPE,
            SquashKind::Dir => DIR_TYPE,
            SquashKind::Symlink => SYMLINK_TYPE,
        }
    }

    fn from_on_disk(value: u16) -> Result<SquashKind, String> {
        match value {
            REG_TYPE => Ok(SquashKind::File),
            DIR_TYPE => Ok(SquashKind::Dir),
            SYMLINK_TYPE => Ok(SquashKind::Symlink),
            other => Err(format!("The directory entry type {other} is not a file, directory or symlink")),
        }
    }
}

/// One image member: a path, its bytes (or symlink target) and its mode.
/// The mode carries permission bits only; the file-type bits belong to the
/// kind. A Dir entry may appear before or instead of the implicit directories
/// its path implies, and its data is ignored.
pub struct SquashEntry<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub kind: SquashKind,
    pub mode: u32,
}

struct Node {
    name: String,
    kind: SquashKind,
    data: Vec<u8>,
    mode: u32,
    children: Vec<usize>,
    number: u32,
    parent: u32,
    ino_pos: usize,
    dir_pos: usize,
    dir_len: usize,
}

fn new_node(name: &str, kind: SquashKind, data: Vec<u8>, mode: u32) -> Node {
    Node {
        name: name.to_string(),
        kind,
        data,
        mode,
        children: Vec::new(),
        number: 0,
        parent: 0,
        ino_pos: 0,
        dir_pos: 0,
        dir_len: 0,
    }
}

fn split_components(name: &str) -> Result<Vec<&str>, String> {
    if name.is_empty() {
        return Err("A squashfs member name is empty".into());
    }
    if name.starts_with('/') {
        return Err(format!("The squashfs member name {name:?} has a leading slash"));
    }
    if name.ends_with('/') {
        return Err(format!("The squashfs member name {name:?} has a trailing slash"));
    }
    let components: Vec<&str> = name.split('/').collect();
    for component in &components {
        if component.is_empty() {
            return Err(format!("The squashfs member name {name:?} has an empty component"));
        }
        if *component == "." || *component == ".." {
            return Err(format!("The squashfs member name {component:?} is not a real name"));
        }
        if component.len() > NAME_MAX {
            return Err(format!("The squashfs component {component:?} is longer than {NAME_MAX} bytes"));
        }
    }
    Ok(components)
}

fn build_tree(entries: &[SquashEntry]) -> Result<Vec<Node>, String> {
    let mut nodes = vec![new_node("", SquashKind::Dir, Vec::new(), IMPLICIT_DIR_MODE)];
    for entry in entries {
        let components = split_components(entry.name)?;
        if entry.mode & !PERMISSION_MASK != 0 {
            return Err(format!(
                "The squashfs mode {:#o} for {:?} carries file-type bits",
                entry.mode, entry.name
            ));
        }
        if entry.kind == SquashKind::Symlink && entry.data.len() > SYMLINK_TARGET_MAX {
            return Err(format!(
                "The symlink target for {:?} is longer than {SYMLINK_TARGET_MAX} bytes",
                entry.name
            ));
        }
        if entry.kind == SquashKind::File && entry.data.len() > u32::MAX as usize {
            return Err(format!("The file {:?} does not fit a 32-bit file size", entry.name));
        }
        let mut current = 0usize;
        for (depth, component) in components.iter().enumerate() {
            let last = depth + 1 == components.len();
            let existing = nodes[current]
                .children
                .iter()
                .copied()
                .find(|&c| nodes[c].name == *component);
            let child = match existing {
                Some(c) => {
                    if last {
                        return Err(format!("The squashfs member {:?} is listed twice", entry.name));
                    }
                    if nodes[c].kind != SquashKind::Dir {
                        return Err(format!(
                            "The squashfs member {:?} passes through the file {:?}",
                            entry.name, nodes[c].name
                        ));
                    }
                    c
                }
                None => {
                    let kind = if last { entry.kind } else { SquashKind::Dir };
                    let mode = if last { entry.mode } else { IMPLICIT_DIR_MODE };
                    let data = match kind {
                        SquashKind::File | SquashKind::Symlink => entry.data.to_vec(),
                        SquashKind::Dir => Vec::new(),
                    };
                    let fresh = nodes.len();
                    nodes[current].children.push(fresh);
                    nodes.push(new_node(component, kind, data, mode));
                    fresh
                }
            };
            current = child;
        }
    }
    let names: Vec<String> = nodes.iter().map(|node| node.name.clone()).collect();
    for node in nodes.iter_mut() {
        node.children.sort_by(|a, b| names[*a].cmp(&names[*b]));
    }
    Ok(nodes)
}

/// Assign inode numbers in a pre-order depth-first walk of the sorted
/// children: every child is numbered on discovery and its subtree recursed
/// immediately after. The root is discovered last and carries the final
/// number, and its parent is the nonexistent number after it.
fn assign_numbers(nodes: &mut [Node]) {
    fn walk(nodes: &mut [Node], index: usize, counter: &mut u32) {
        let children = nodes[index].children.clone();
        for child in children {
            nodes[child].number = *counter;
            *counter += 1;
            walk(nodes, child, counter);
        }
    }
    let mut counter = 1;
    walk(nodes, 0, &mut counter);
    nodes[0].number = counter;
    fn set_parents(nodes: &mut [Node], index: usize) {
        let children = nodes[index].children.clone();
        for child in children {
            nodes[child].parent = nodes[index].number;
            set_parents(nodes, child);
        }
    }
    set_parents(nodes, 0);
    nodes[0].parent = nodes[0].number + 1;
}

struct Builder {
    file_data: Vec<u8>,
    inode_stream: Vec<u8>,
    dir_stream: Vec<u8>,
}

impl Builder {
    fn put_inode_header(&mut self, kind: u16, mode: u32, number: u32) {
        put_u16(&mut self.inode_stream, kind);
        put_u16(&mut self.inode_stream, mode as u16);
        put_u16(&mut self.inode_stream, 0);
        put_u16(&mut self.inode_stream, 0);
        put_u32(&mut self.inode_stream, 0);
        put_u32(&mut self.inode_stream, number);
    }

    /// Emit one member in post-order: a file appends its data blocks then
    /// its REG inode, a symlink appends only its inode, and a directory
    /// emits its whole subtree first and then reserves its own LDIR inode,
    /// whose directory location fields are patched once the directory
    /// stream exists.
    fn emit(&mut self, nodes: &mut [Node], index: usize) {
        let children = nodes[index].children.clone();
        let (kind, mode, number, parent, data_len) = {
            let node = &nodes[index];
            (node.kind, node.mode, node.number, node.parent, node.data.len())
        };
        let data = match kind {
            SquashKind::File | SquashKind::Symlink => std::mem::take(&mut nodes[index].data),
            SquashKind::Dir => Vec::new(),
        };
        match kind {
            SquashKind::File => {
                let start_block = 96 + self.file_data.len();
                let mut block_list = Vec::new();
                for chunk in data.chunks(BLOCK_SIZE as usize) {
                    block_list.push(UNCOMPRESSED_BLOCK_BIT | chunk.len() as u32);
                    self.file_data.extend_from_slice(chunk);
                }
                nodes[index].ino_pos = self.inode_stream.len();
                self.put_inode_header(REG_TYPE, mode, number);
                put_u32(&mut self.inode_stream, start_block as u32);
                put_u32(&mut self.inode_stream, INVALID_FRAG);
                put_u32(&mut self.inode_stream, 0);
                put_u32(&mut self.inode_stream, data_len as u32);
                for entry in block_list {
                    put_u32(&mut self.inode_stream, entry);
                }
            }
            SquashKind::Symlink => {
                nodes[index].ino_pos = self.inode_stream.len();
                self.put_inode_header(SYMLINK_TYPE, mode, number);
                put_u32(&mut self.inode_stream, 1);
                put_u32(&mut self.inode_stream, data_len as u32);
                self.inode_stream.extend_from_slice(&data);
            }
            SquashKind::Dir => {
                for child in children {
                    self.emit(nodes, child);
                }
                let child_dirs = nodes[index]
                    .children
                    .iter()
                    .filter(|&&c| nodes[c].kind == SquashKind::Dir)
                    .count();
                nodes[index].ino_pos = self.inode_stream.len();
                self.put_inode_header(LDIR_TYPE, mode, number);
                put_u32(&mut self.inode_stream, 2 + child_dirs as u32);
                put_u32(&mut self.inode_stream, 0);
                put_u32(&mut self.inode_stream, 0);
                put_u32(&mut self.inode_stream, parent);
                put_u16(&mut self.inode_stream, 0);
                put_u16(&mut self.inode_stream, 0);
                put_u32(&mut self.inode_stream, INVALID_XATTR);
            }
        }
    }
}

fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// One metadata chunk of a logical stream: where it starts in the stream,
/// where its payload lands in the concatenated payloads, how long it is and
/// where it sits relative to the start of its table.
struct Chunk {
    stream_start: usize,
    concat_start: usize,
    len: usize,
    rel: u64,
}

fn slice_stream(stream: &[u8]) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut position = 0;
    let mut rel = 0u64;
    let mut concat = 0usize;
    while position < stream.len() {
        let end = (position + METADATA_SIZE).min(stream.len());
        chunks.push(Chunk {
            stream_start: position,
            concat_start: concat,
            len: end - position,
            rel,
        });
        rel += 2 + (end - position) as u64;
        concat += end - position;
        position = end;
    }
    chunks
}

fn chunk_containing(chunks: &[Chunk], stream_position: usize) -> Result<&Chunk, String> {
    let index = chunks.partition_point(|chunk| chunk.stream_start <= stream_position);
    if index == 0 {
        return Err("A metadata stream offset has no chunk".into());
    }
    Ok(&chunks[index - 1])
}

/// Build the directory groups of one directory in post-order: every child's
/// subtree first, then the groups of the directory itself. A group is a
/// maximal run of consecutive children whose inodes start within one inode
/// chunk, capped at 256 entries; an inode may straddle the chunk end.
fn emit_dirs(nodes: &mut [Node], index: usize, inode_chunks: &[Chunk], dir_stream: &mut Vec<u8>) {
    let children = nodes[index].children.clone();
    for child in &children {
        emit_dirs(nodes, *child, inode_chunks, dir_stream);
    }
    if children.is_empty() {
        return;
    }
    nodes[index].dir_pos = dir_stream.len();
    let mut position = 0;
    while position < children.len() {
        let run_chunk =
            chunk_containing(inode_chunks, nodes[children[position]].ino_pos).expect("an inode lies inside a chunk");
        let base = nodes[children[position]].number;
        let mut run_end = position + 1;
        while run_end - position < DIR_COUNT_MAX && run_end < children.len() {
            let next = chunk_containing(inode_chunks, nodes[children[run_end]].ino_pos)
                .expect("an inode lies inside a chunk");
            if next.rel != run_chunk.rel {
                break;
            }
            run_end += 1;
        }
        put_u32(dir_stream, (run_end - position - 1) as u32);
        put_u32(dir_stream, run_chunk.rel as u32);
        put_u32(dir_stream, base);
        for child in position..run_end {
            let node = &nodes[children[child]];
            let chunk = chunk_containing(inode_chunks, node.ino_pos).expect("an inode lies inside a chunk");
            put_u16(dir_stream, (node.ino_pos - chunk.stream_start) as u16);
            put_u16(dir_stream, (node.number - base) as u16);
            put_u16(dir_stream, node.kind.on_disk());
            put_u16(dir_stream, (node.name.len() - 1) as u16);
            dir_stream.extend_from_slice(node.name.as_bytes());
        }
        position = run_end;
    }
    nodes[index].dir_len = dir_stream.len() - nodes[index].dir_pos;
}

/// The mkinode of every inode number: where its inode starts, relative to
/// the inode table.
fn mkinodes_of(nodes: &[Node], inode_chunks: &[Chunk], inodes: usize) -> Result<Vec<u64>, String> {
    let mut table = vec![0u64; inodes];
    let mut filled = vec![false; inodes];
    for node in nodes {
        let chunk = chunk_containing(inode_chunks, node.ino_pos)?;
        let offset = node.ino_pos - chunk.stream_start;
        table[(node.number - 1) as usize] = (chunk.rel << 16) | offset as u64;
        filled[(node.number - 1) as usize] = true;
    }
    for (index, &present) in filled.iter().enumerate() {
        if !present {
            return Err(format!("The inode lookup entry for inode {} is missing", index + 1));
        }
    }
    Ok(table)
}

/// Write a squashfs 4.0 image: the entries describe a tree by path, the
/// writer lays it out, and every byte it emits is deterministic.
pub fn build(entries: &[SquashEntry]) -> Result<Vec<u8>, String> {
    let mut nodes = build_tree(entries)?;
    assign_numbers(&mut nodes);
    let inodes = nodes.len() as u32;

    let mut builder = Builder {
        file_data: Vec::new(),
        inode_stream: Vec::new(),
        dir_stream: Vec::new(),
    };
    builder.emit(&mut nodes, 0);
    if builder.file_data.len() + 96 > u32::MAX as usize {
        return Err("The file data does not fit a 32-bit block address".into());
    }

    let inode_chunks = slice_stream(&builder.inode_stream);
    emit_dirs(&mut nodes, 0, &inode_chunks, &mut builder.dir_stream);
    let dir_chunks = slice_stream(&builder.dir_stream);

    for node in nodes.iter_mut() {
        if node.kind != SquashKind::Dir {
            continue;
        }
        let (start_block, offset) = if node.dir_len > 0 {
            let chunk = chunk_containing(&dir_chunks, node.dir_pos)
                .expect("directory data lies inside a chunk");
            (chunk.rel, node.dir_pos - chunk.stream_start)
        } else {
            (0, 0)
        };
        let at = node.ino_pos;
        builder.inode_stream[at + 20..at + 24].copy_from_slice(&((node.dir_len + 3) as u32).to_le_bytes());
        builder.inode_stream[at + 24..at + 28].copy_from_slice(&(start_block as u32).to_le_bytes());
        builder.inode_stream[at + 34..at + 36].copy_from_slice(&(offset as u16).to_le_bytes());
    }

    let mut out: Vec<u8> = vec![0; 96];
    out.extend_from_slice(&builder.file_data);
    let inode_table_start = out.len() as u64;
    for chunk in &inode_chunks {
        put_u16(&mut out, STORED_CHUNK_BIT | chunk.len as u16);
        out.extend_from_slice(
            &builder.inode_stream[chunk.stream_start..chunk.stream_start + chunk.len],
        );
    }
    let directory_table_start = out.len() as u64;
    for chunk in &dir_chunks {
        put_u16(&mut out, STORED_CHUNK_BIT | chunk.len as u16);
        out.extend_from_slice(
            &builder.dir_stream[chunk.stream_start..chunk.stream_start + chunk.len],
        );
    }
    let fragment_table_start = out.len() as u64;

    let mkinodes = mkinodes_of(&nodes, &inode_chunks, inodes as usize)?;
    let mut lookup_positions = Vec::new();
    for chunk in mkinodes.chunks(LOOKUP_ENTRIES) {
        lookup_positions.push(out.len() as u64);
        put_u16(&mut out, STORED_CHUNK_BIT | (chunk.len() * 8) as u16);
        for mkinode in chunk {
            put_u64(&mut out, *mkinode);
        }
    }
    let lookup_table_start = out.len() as u64;
    for position in &lookup_positions {
        put_u64(&mut out, *position);
    }
    let id_data_start = out.len() as u64;
    put_u16(&mut out, STORED_CHUNK_BIT | 4);
    put_u32(&mut out, 0);
    let id_table_start = out.len() as u64;
    put_u64(&mut out, id_data_start);
    let bytes_used = out.len() as u64;

    out[0..4].copy_from_slice(&MAGIC);
    out[4..8].copy_from_slice(&inodes.to_le_bytes());
    out[8..12].copy_from_slice(&0u32.to_le_bytes());
    out[12..16].copy_from_slice(&BLOCK_SIZE.to_le_bytes());
    out[16..20].copy_from_slice(&0u32.to_le_bytes());
    out[20..22].copy_from_slice(&ZLIB_ID.to_le_bytes());
    out[22..24].copy_from_slice(&BLOCK_LOG.to_le_bytes());
    out[24..26].copy_from_slice(&FLAGS.to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&SQUASHFS_MAJOR.to_le_bytes());
    out[30..32].copy_from_slice(&SQUASHFS_MINOR.to_le_bytes());
    out[32..40].copy_from_slice(&mkinodes[(nodes[0].number - 1) as usize].to_le_bytes());
    out[40..48].copy_from_slice(&bytes_used.to_le_bytes());
    out[48..56].copy_from_slice(&id_table_start.to_le_bytes());
    out[56..64].copy_from_slice(&u64::MAX.to_le_bytes());
    out[64..72].copy_from_slice(&inode_table_start.to_le_bytes());
    out[72..80].copy_from_slice(&directory_table_start.to_le_bytes());
    out[80..88].copy_from_slice(&fragment_table_start.to_le_bytes());
    out[88..96].copy_from_slice(&lookup_table_start.to_le_bytes());
    Ok(out)
}

/// One member read back from an image. The name is the component name; the
/// path is built by joining the names from the root.
#[derive(Debug)]
pub struct ParsedNode {
    pub name: String,
    pub kind: SquashKind,
    pub mode: u32,
    pub data: Vec<u8>,
    pub children: Vec<ParsedNode>,
    pub ino: u32,
    pub parent: u32,
    pub groups: usize,
}

/// One image read back: the superblock fields the reader verifies and the
/// root node with its whole subtree.
#[derive(Debug)]
pub struct ParsedFs {
    pub inodes: u32,
    pub block_size: u32,
    pub block_log: u16,
    pub flags: u16,
    pub no_ids: u16,
    pub mkfs_time: u32,
    pub bytes_used: u64,
    pub root: ParsedNode,
}

struct RawInode {
    kind: SquashKind,
    mode: u32,
    number: u32,
    parent: u32,
    nlink: u32,
    file_size: u64,
    start_block: u64,
    target: Vec<u8>,
    blocks: Vec<u32>,
    dir_start: u64,
    dir_offset: u16,
}

struct Stream {
    payload: Vec<u8>,
    chunks: Vec<Chunk>,
}

impl Stream {
    fn walk(image: &[u8], start: usize, end: usize, label: &str) -> Result<Stream, String> {
        if end < start {
            return Err(format!("The {label} table end precedes its start"));
        }
        let mut position = start;
        let mut payload = Vec::new();
        let mut chunks = Vec::new();
        while position < end {
            if position + 2 > end {
                return Err(format!("The {label} table runs past its region"));
            }
            let header =
                u16::from_le_bytes(image[position..position + 2].try_into().expect("two bytes"));
            if header & STORED_CHUNK_BIT == 0 {
                return Err(format!(
                    "A {label} metadata chunk is compressed, which this reader does not decode"
                ));
            }
            let size = (header & !STORED_CHUNK_BIT) as usize;
            if position + 2 + size > end {
                return Err(format!("A {label} metadata chunk runs past its region"));
            }
            let concat_start = payload.len();
            payload.extend_from_slice(&image[position + 2..position + 2 + size]);
            chunks.push(Chunk {
                stream_start: position - start,
                concat_start,
                len: size,
                rel: (position - start) as u64,
            });
            position += 2 + size;
        }
        Ok(Stream { payload, chunks })
    }

    fn read(&self, rel: u64, offset: usize, len: usize) -> Result<Vec<u8>, String> {
        let index = self.chunks.partition_point(|chunk| chunk.rel <= rel);
        if index == 0 {
            return Err(format!("The location {rel:#x} has no metadata chunk"));
        }
        let chunk = &self.chunks[index - 1];
        let base = chunk.concat_start + offset;
        if base + len > self.payload.len() {
            return Err(format!("The {len}-byte read at {rel:#x}:{offset} runs past the table"));
        }
        Ok(self.payload[base..base + len].to_vec())
    }
}

fn read_u16(data: &[u8], at: usize) -> Result<u16, String> {
    Ok(u16::from_le_bytes(
        data.get(at..at + 2)
            .ok_or_else(|| "a truncated field".to_string())?
            .try_into()
            .expect("two bytes"),
    ))
}

fn read_u32(data: &[u8], at: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(
        data.get(at..at + 4)
            .ok_or_else(|| "a truncated field".to_string())?
            .try_into()
            .expect("four bytes"),
    ))
}

fn read_u64(data: &[u8], at: usize) -> Result<u64, String> {
    Ok(u64::from_le_bytes(
        data.get(at..at + 8)
            .ok_or_else(|| "a truncated field".to_string())?
            .try_into()
            .expect("eight bytes"),
    ))
}

fn read_inode(
    inode_stream: &Stream,
    mkinode: u64,
    no_ids: u16,
    block_size: u32,
) -> Result<RawInode, String> {
    let rel = mkinode >> 16;
    let offset = (mkinode & 0xffff) as usize;
    let base = inode_stream.read(rel, offset, 16)?;
    let kind_id = read_u16(&base, 0)?;
    let mode = read_u16(&base, 2)? as u32;
    let uid = read_u16(&base, 4)?;
    let guid = read_u16(&base, 6)?;
    let number = read_u32(&base, 12)?;
    if mode & 0o170000 != 0 {
        return Err("A stored inode mode carries file-type bits".into());
    }
    if number == 0 {
        return Err("An inode carries the number zero".into());
    }
    if uid >= no_ids || guid >= no_ids {
        return Err("An inode references an id index the id table does not carry".into());
    }
    let mut raw = RawInode {
        kind: SquashKind::File,
        mode,
        number,
        parent: 0,
        nlink: 1,
        file_size: 0,
        start_block: 0,
        target: Vec::new(),
        blocks: Vec::new(),
        dir_start: 0,
        dir_offset: 0,
    };
    match kind_id {
        REG_TYPE => {
            let rest = inode_stream.read(rel, offset, REG_SIZE)?;
            raw.start_block = read_u32(&rest, 16)? as u64;
            let fragment = read_u32(&rest, 20)?;
            let block_offset = read_u32(&rest, 24)?;
            raw.file_size = read_u32(&rest, 28)? as u64;
            if fragment != INVALID_FRAG || block_offset != 0 {
                return Err(
                    "A regular file inode carries a fragment, which this reader does not decode"
                        .into(),
                );
            }
            let blocks = if raw.file_size == 0 {
                0
            } else {
                raw.file_size.div_ceil(block_size as u64)
            };
            let list = inode_stream.read(rel, offset + REG_SIZE, (blocks * 4) as usize)?;
            let mut total = 0u64;
            for index in 0..blocks as usize {
                let entry = read_u32(&list, index * 4)?;
                if entry & UNCOMPRESSED_BLOCK_BIT == 0 {
                    return Err(
                        "A regular file block is compressed, which this reader does not decode".into()
                    );
                }
                let size = (entry & !UNCOMPRESSED_BLOCK_BIT) as u64;
                if size > block_size as u64 {
                    return Err("A regular file block is larger than the block size".into());
                }
                total += size;
                raw.blocks.push(entry);
            }
            if total != raw.file_size {
                return Err("A regular file's block list does not cover its file size".into());
            }
            raw.kind = SquashKind::File;
        }
        LDIR_TYPE => {
            let rest = inode_stream.read(rel, offset, LDIR_SIZE)?;
            raw.nlink = read_u32(&rest, 16)?;
            raw.file_size = read_u32(&rest, 20)? as u64;
            raw.dir_start = read_u32(&rest, 24)? as u64;
            raw.parent = read_u32(&rest, 28)?;
            let i_count = read_u16(&rest, 32)?;
            raw.dir_offset = read_u16(&rest, 34)?;
            let xattr = read_u32(&rest, 36)?;
            if raw.file_size < 3 {
                return Err("A directory smaller than three bytes carries no room for dot entries".into());
            }
            if i_count != 0 || xattr != INVALID_XATTR {
                return Err("The reader decodes a directory without an index or extended attributes".into());
            }
            raw.kind = SquashKind::Dir;
        }
        SYMLINK_TYPE => {
            let rest = inode_stream.read(rel, offset, SYMLINK_SIZE)?;
            raw.nlink = read_u32(&rest, 16)?;
            let target_len = read_u32(&rest, 20)? as usize;
            if target_len > SYMLINK_TARGET_MAX {
                return Err("A symlink target is larger than a page".into());
            }
            raw.target = inode_stream.read(rel, offset + SYMLINK_SIZE, target_len)?;
            raw.file_size = target_len as u64;
            raw.kind = SquashKind::Symlink;
        }
        DIR_TYPE => {
            let rest = inode_stream.read(rel, offset, REG_SIZE)?;
            raw.dir_start = read_u32(&rest, 16)? as u64;
            raw.nlink = read_u32(&rest, 20)?;
            raw.file_size = read_u16(&rest, 24)? as u64;
            raw.dir_offset = read_u16(&rest, 26)?;
            raw.parent = read_u32(&rest, 28)?;
            if raw.file_size < 3 {
                return Err("A directory smaller than three bytes carries no room for dot entries".into());
            }
            raw.kind = SquashKind::Dir;
        }
        other => return Err(format!("The inode type {other} is not a file, directory or symlink")),
    }
    Ok(raw)
}

fn read_file(image: &[u8], raw: &RawInode) -> Result<Vec<u8>, String> {
    let mut position = raw.start_block as usize;
    let mut data = Vec::with_capacity(raw.file_size as usize);
    for entry in &raw.blocks {
        let size = (entry & !UNCOMPRESSED_BLOCK_BIT) as usize;
        if position + size > image.len() {
            return Err("A regular file block runs past the image".into());
        }
        data.extend_from_slice(&image[position..position + size]);
        position += size;
    }
    Ok(data)
}

/// One entry a directory group carries: the child name and type, the number
/// the directory entry claims and the mkinode that locates the child inode.
struct DirEntry {
    name: String,
    kind: SquashKind,
    number: u32,
    mkinode: u64,
}

fn read_directory(dir_stream: &Stream, raw: &RawInode) -> Result<(Vec<DirEntry>, usize), String> {
    if raw.file_size == 3 {
        return Ok((Vec::new(), 0));
    }
    let data = dir_stream.read(raw.dir_start, raw.dir_offset as usize, (raw.file_size - 3) as usize)?;
    let mut entries = Vec::new();
    let mut groups = 0;
    let mut position = 0;
    while position < data.len() {
        if position + 12 > data.len() {
            return Err("A directory header runs past the directory data".into());
        }
        let count = read_u32(&data, position)?;
        let start_block = read_u32(&data, position + 4)?;
        let base = read_u32(&data, position + 8)?;
        position += 12;
        if count as usize >= DIR_COUNT_MAX {
            return Err("A directory group carries 256 or more entries".into());
        }
        groups += 1;
        for _ in 0..=count {
            if position + 8 > data.len() {
                return Err("A directory entry runs past the directory data".into());
            }
            let offset = read_u16(&data, position)?;
            let relative = read_u16(&data, position + 2)? as i16;
            let kind = SquashKind::from_on_disk(read_u16(&data, position + 4)?)?;
            let name_len = read_u16(&data, position + 6)?;
            position += 8;
            if name_len as usize > NAME_MAX {
                return Err("A directory entry name is longer than 255 bytes".into());
            }
            if position + name_len as usize + 1 > data.len() {
                return Err("A directory entry name runs past the directory data".into());
            }
            let name = String::from_utf8(data[position..position + name_len as usize + 1].to_vec())
                .map_err(|e| format!("A directory entry name is not text: {e}"))?;
            position += name_len as usize + 1;
            let number = base as i64 + relative as i64;
            if number < 1 {
                return Err("A directory entry points below inode one".into());
            }
            entries.push(DirEntry {
                name,
                kind,
                number: number as u32,
                mkinode: ((start_block as u64) << 16) | offset as u64,
            });
        }
    }
    Ok((entries, groups))
}

fn read_node(
    image: &[u8],
    inode_stream: &Stream,
    dir_stream: &Stream,
    mkinode: u64,
    no_ids: u16,
    block_size: u32,
    seen: &mut std::collections::BTreeMap<u32, u64>,
) -> Result<ParsedNode, String> {
    let raw = read_inode(inode_stream, mkinode, no_ids, block_size)?;
    if seen.contains_key(&raw.number) {
        return Err(format!("The inode number {} is used twice", raw.number));
    }
    seen.insert(raw.number, mkinode);
    let mut children = Vec::new();
    let mut groups = 0;
    let data = match raw.kind {
        SquashKind::Dir => {
            let (entries, group_count) = read_directory(dir_stream, &raw)?;
            groups = group_count;
            for entry in entries {
                let mut child = read_node(
                    image,
                    inode_stream,
                    dir_stream,
                    entry.mkinode,
                    no_ids,
                    block_size,
                    seen,
                )?;
                if child.ino != entry.number {
                    return Err(format!(
                        "The directory entry for {:?} claims inode {}, but the inode carries {}",
                        entry.name, entry.number, child.ino
                    ));
                }
                if child.kind != entry.kind {
                    return Err(format!(
                        "The directory entry for {:?} claims type {:?}, but the inode is {:?}",
                        entry.name, entry.kind, child.kind
                    ));
                }
                child.name = entry.name;
                children.push(child);
            }
            let child_dirs = children
                .iter()
                .filter(|child| child.kind == SquashKind::Dir)
                .count();
            if raw.nlink != 2 + child_dirs as u32 {
                return Err(format!(
                    "The directory {} carries nlink {}, expected {}",
                    raw.number,
                    raw.nlink,
                    2 + child_dirs
                ));
            }
            Vec::new()
        }
        SquashKind::File => read_file(image, &raw)?,
        SquashKind::Symlink => raw.target.clone(),
    };
    Ok(ParsedNode {
        name: String::new(),
        kind: raw.kind,
        mode: raw.mode,
        data,
        children,
        ino: raw.number,
        parent: raw.parent,
        groups,
    })
}

/// Read a squashfs image and verify every table the kernel checks at mount
/// time, then walk the tree and return the root node with its subtree.
pub fn parse(image: &[u8]) -> Result<ParsedFs, String> {
    if image.len() < 96 {
        return Err("The image is shorter than the 96-byte superblock".into());
    }
    if image[0..4] != MAGIC {
        return Err("The image does not start with the hsqs magic".into());
    }
    let inodes = read_u32(image, 4)?;
    let mkfs_time = read_u32(image, 8)?;
    let block_size = read_u32(image, 12)?;
    let fragments = read_u32(image, 16)?;
    let compression = read_u16(image, 20)?;
    let block_log = read_u16(image, 22)?;
    let flags = read_u16(image, 24)?;
    let no_ids = read_u16(image, 26)?;
    let major = read_u16(image, 28)?;
    let minor = read_u16(image, 30)?;
    let root_inode = read_u64(image, 32)?;
    let bytes_used = read_u64(image, 40)?;
    let id_table_start = read_u64(image, 48)?;
    let xattr_id_table_start = read_u64(image, 56)?;
    let inode_table_start = read_u64(image, 64)?;
    let directory_table_start = read_u64(image, 72)?;
    let _fragment_table_start = read_u64(image, 80)?;
    let lookup_table_start = read_u64(image, 88)?;

    if major != SQUASHFS_MAJOR || minor != SQUASHFS_MINOR {
        return Err(format!("The image declares squashfs {major}.{minor}, expected 4.0"));
    }
    if inodes == 0 {
        return Err("The image declares no inodes".into());
    }
    if compression != ZLIB_ID {
        return Err("The image declares a compression id this reader does not decode".into());
    }
    if block_log > 20 || block_size != 1u32 << block_log || block_size > 1048576 || block_size < 4096 {
        return Err(format!(
            "The image declares an impossible block geometry: size {block_size}, log {block_log}"
        ));
    }
    if fragments != 0 {
        return Err("The image carries fragments, which this reader does not decode".into());
    }
    if no_ids == 0 {
        return Err("The image declares no id table entries".into());
    }
    if mkfs_time != 0 {
        return Err("The image carries a creation time, which this product never writes".into());
    }
    if xattr_id_table_start != u64::MAX {
        return Err("The image carries an xattr id table, which this reader does not decode".into());
    }
    if bytes_used != image.len() as u64 {
        return Err(format!(
            "The image declares {bytes_used} bytes used but carries {}",
            image.len()
        ));
    }
    if inode_table_start < 96
        || inode_table_start >= directory_table_start
        || directory_table_start >= lookup_table_start
        || lookup_table_start >= id_table_start
        || id_table_start >= bytes_used
    {
        return Err("The table positions are not ordered".into());
    }

    let it = inode_table_start as usize;
    let dt = directory_table_start as usize;
    let lt = lookup_table_start as usize;
    let idt = id_table_start as usize;

    let id_index = read_u64(image, idt)?;
    if bytes_used - idt as u64 != 8
        || id_index >= id_table_start
        || id_table_start - id_index > CHUNK_SPREAD
    {
        return Err("The id index table does not span exactly the bytes after the id table start".into());
    }

    let index_blocks = inodes as usize / LOOKUP_ENTRIES
        + usize::from(inodes as usize % LOOKUP_ENTRIES != 0);
    if id_index != lt as u64 + index_blocks as u64 * 8 {
        return Err("The inode lookup index does not span exactly up to the id data chunk".into());
    }
    let mut lookup_index = Vec::with_capacity(index_blocks);
    for index in 0..index_blocks {
        lookup_index.push(read_u64(image, lt + index * 8)?);
    }
    for index in 0..index_blocks.saturating_sub(1) {
        if lookup_index[index] >= lookup_index[index + 1]
            || lookup_index[index + 1] - lookup_index[index] > CHUNK_SPREAD
        {
            return Err("The inode lookup index is not ascending within a chunk".into());
        }
    }
    let last = *lookup_index.last().expect("at least one index block");
    if last >= lt as u64 || lt as u64 - last > CHUNK_SPREAD {
        return Err("The last inode lookup data chunk is not just below the lookup table".into());
    }
    let dir_table_end = lookup_index[0] as usize;
    if dt > dir_table_end {
        return Err("The directory table runs past the first lookup data chunk".into());
    }

    let inode_stream = Stream::walk(image, it, dt, "inode")?;
    let dir_stream = Stream::walk(image, dt, dir_table_end, "directory")?;

    let id_header = read_u16(image, id_index as usize)?;
    if id_header & STORED_CHUNK_BIT == 0
        || (id_header & !STORED_CHUNK_BIT) as u64 != 4 * no_ids as u64
    {
        return Err("The id data chunk header is not a stored chunk of the declared size".into());
    }
    if read_u32(image, id_index as usize + 2)? != 0 {
        return Err("The first id table entry does not map index zero to uid zero".into());
    }

    let mut seen = std::collections::BTreeMap::new();
    let root = read_node(image, &inode_stream, &dir_stream, root_inode, no_ids, block_size, &mut seen)?;
    if seen.len() != inodes as usize {
        return Err(format!(
            "The image carries {} inodes but the superblock declares {}",
            seen.len(),
            inodes
        ));
    }
    for ino in 1..=inodes {
        let mkinode = seen
            .get(&ino)
            .copied()
            .ok_or_else(|| format!("The inode {ino} is unreachable"))?;
        let block = (ino - 1) / LOOKUP_ENTRIES as u32;
        let slot = (ino - 1) % LOOKUP_ENTRIES as u32;
        let at = lookup_index[block as usize] as usize + 2 + slot as usize * 8;
        let entry = read_u64(image, at)?;
        if entry != mkinode {
            return Err(format!(
                "The lookup table entry for inode {ino} is {entry:#x}, expected {mkinode:#x}"
            ));
        }
    }

    Ok(ParsedFs {
        inodes,
        block_size,
        block_log,
        flags,
        no_ids,
        mkfs_time,
        bytes_used,
        root,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn file<'a>(name: &'a str, data: &'a [u8], mode: u32) -> SquashEntry<'a> {
        SquashEntry {
            name,
            data,
            kind: SquashKind::File,
            mode,
        }
    }

    pub(super) fn dir(name: &str, mode: u32) -> SquashEntry<'_> {
        SquashEntry {
            name,
            data: b"",
            kind: SquashKind::Dir,
            mode,
        }
    }

    pub(super) fn symlink<'a>(name: &'a str, target: &'a [u8], mode: u32) -> SquashEntry<'a> {
        SquashEntry {
            name,
            data: target,
            kind: SquashKind::Symlink,
            mode,
        }
    }

    fn expected_map(entries: &[SquashEntry]) -> std::collections::BTreeMap<String, (SquashKind, u32, Vec<u8>)> {
        let mut out = std::collections::BTreeMap::new();
        for e in entries {
            let mut path = String::new();
            let components: Vec<&str> = e.name.split('/').collect();
            for (depth, component) in components.iter().enumerate() {
                if !path.is_empty() {
                    path.push('/');
                }
                path.push_str(component);
                if depth + 1 != components.len() && !out.contains_key(&path) {
                    out.insert(path.clone(), (SquashKind::Dir, IMPLICIT_DIR_MODE, Vec::new()));
                }
            }
            out.insert(e.name.to_string(), (e.kind, e.mode, e.data.to_vec()));
        }
        out
    }

    fn parsed_map(node: &ParsedNode) -> std::collections::BTreeMap<String, (SquashKind, u32, Vec<u8>)> {
        fn walk(
            node: &ParsedNode,
            prefix: &str,
            out: &mut std::collections::BTreeMap<String, (SquashKind, u32, Vec<u8>)>,
        ) {
            for child in &node.children {
                let path = if prefix.is_empty() {
                    child.name.clone()
                } else {
                    format!("{prefix}/{}", child.name)
                };
                out.insert(path.clone(), (child.kind, child.mode, child.data.clone()));
                walk(child, &path, out);
            }
        }
        let mut out = std::collections::BTreeMap::new();
        walk(node, "", &mut out);
        out
    }

    #[test]
    fn a_built_image_round_trips_through_the_reader() {
        let big: Vec<u8> = (0..(2 * BLOCK_SIZE as usize + 777))
            .map(|index| (index % 251) as u8)
            .collect();
        let long_name = format!("{}d", "n".repeat(NAME_MAX - 1));
        let entries = vec![
            dir("usr/share/doc", 0o755),
            file("usr/share/doc/readme.txt", b"hello", 0o644),
            file("usr/bin/tool", b"#!/bin/sh\nexit 0\n", 0o755),
            dir("empty", 0o755),
            file("zero.bin", b"", 0o644),
            symlink("link", b"usr/share/doc/readme.txt", 0o777),
            file("big.bin", &big, 0o644),
            file(&long_name, b"x", 0o644),
        ];
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed_map(&parsed.root), expected_map(&entries));
        assert_eq!(parsed.root.kind, SquashKind::Dir);
        assert!(parsed.root.children.len() >= 5);
    }

    #[test]
    fn the_superblock_declares_the_kernel_expected_constants() {
        let entries = vec![file("a.txt", b"data", 0o644)];
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(&image[0..4], b"hsqs");
        assert_eq!(parsed.inodes, 2);
        assert_eq!(parsed.block_size, BLOCK_SIZE);
        assert_eq!(parsed.block_log, BLOCK_LOG);
        assert_eq!(parsed.no_ids, 1);
        assert_eq!(parsed.mkfs_time, 0);
        assert_eq!(parsed.bytes_used, image.len() as u64);
        assert_eq!(read_u16(&image, 24).expect("flags"), FLAGS);
        assert_eq!(read_u16(&image, 28).expect("major"), SQUASHFS_MAJOR);
        assert_eq!(read_u16(&image, 30).expect("minor"), SQUASHFS_MINOR);
        assert_eq!(read_u32(&image, 16).expect("fragments"), 0);
        assert_eq!(read_u64(&image, 56).expect("xattr"), u64::MAX);
        let idt = read_u64(&image, 48).expect("id table") as usize;
        assert_eq!(image.len() - idt, 8);
        let lt = read_u64(&image, 88).expect("lookup table") as usize;
        assert!(idt > lt);
    }

    #[test]
    fn inode_numbers_run_pre_order_with_the_root_last() {
        let entries = vec![
            dir("sub", 0o755),
            dir("sub/inner", 0o755),
            file("sub/inner/x", b"x", 0o644),
            file("sub/deep.txt", b"deep", 0o644),
            file("alpha.txt", b"a", 0o644),
            file("zeta.txt", b"z", 0o644),
        ];
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed.inodes, 7);
        assert_eq!(parsed.root.ino, 7);
        assert_eq!(parsed.root.parent, 8);
        let alpha = &parsed.root.children[0];
        let sub = &parsed.root.children[1];
        let zeta = &parsed.root.children[2];
        assert_eq!(
            (alpha.name.as_str(), sub.name.as_str(), zeta.name.as_str()),
            ("alpha.txt", "sub", "zeta.txt")
        );
        assert_eq!((alpha.ino, sub.ino, zeta.ino), (1, 2, 6));
        let deep = &sub.children[0];
        let inner = &sub.children[1];
        assert_eq!((deep.name.as_str(), inner.name.as_str()), ("deep.txt", "inner"));
        assert_eq!((deep.ino, inner.ino), (3, 4));
        assert_eq!(inner.children[0].name, "x");
        assert_eq!(inner.children[0].ino, 5);
        // Only directory inodes carry a parent; a file inode reports zero.
        assert_eq!(sub.parent, 7);
        assert_eq!(inner.parent, 2);
        assert_eq!(alpha.parent, 0);
        assert_eq!(zeta.parent, 0);
        assert_eq!(deep.parent, 0);
        assert_eq!(inner.children[0].parent, 0);
    }

    #[test]
    fn the_directory_of_500_files_splits_into_multiple_groups() {
        let names: Vec<String> = (0..500).map(|index| format!("f{index:03}")).collect();
        let entries: Vec<SquashEntry> = names.iter().map(|name| file(name, b"x", 0o644)).collect();
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed.root.children.len(), 500);
        assert!(parsed.root.groups >= 2, "500 entries cannot share one group");
        for (index, child) in parsed.root.children.iter().enumerate() {
            assert_eq!(child.name, format!("f{index:03}"));
            assert_eq!(child.data, b"x");
        }
    }

    #[test]
    fn an_inode_that_straddles_a_chunk_boundary_round_trips() {
        let names: Vec<String> = (0..250).map(|index| format!("s{index:03}")).collect();
        let entries: Vec<SquashEntry> = names.iter().map(|name| file(name, b"y", 0o644)).collect();
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed.root.children.len(), 250);
        for child in &parsed.root.children {
            assert_eq!(child.data, b"y");
        }
    }

    #[test]
    fn a_file_larger_than_the_block_size_round_trips() {
        let data: Vec<u8> = (0..(BLOCK_SIZE as usize + 4096))
            .map(|index| (index / 7) as u8)
            .collect();
        let entries = vec![file("large.bin", &data, 0o644)];
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed.root.children.len(), 1);
        assert_eq!(parsed.root.children[0].data, data);
    }

    #[test]
    fn an_empty_filesystem_is_a_bare_root() {
        let image = build(&[]).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed.inodes, 1);
        assert_eq!(parsed.root.kind, SquashKind::Dir);
        assert!(parsed.root.children.is_empty());
        assert_eq!(parsed.root.groups, 0);
    }

    #[test]
    fn an_empty_directory_and_a_zero_byte_file_round_trip() {
        let entries = vec![
            dir("emptydir", 0o755),
            file("f.txt", b"ab", 0o644),
            file("zerofile", b"", 0o644),
        ];
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed_map(&parsed.root), expected_map(&entries));
        assert_eq!(parsed.root.children[0].groups, 0);
    }

    #[test]
    fn symlinks_round_trip_with_their_targets() {
        let entries = vec![
            symlink("link", b"../elsewhere/target", 0o777),
            dir("d", 0o755),
            symlink("d/inner", b"inner-target", 0o777),
        ];
        let image = build(&entries).expect("the image builds");
        let parsed = parse(&image).expect("the image parses");
        assert_eq!(parsed_map(&parsed.root), expected_map(&entries));
    }

    #[test]
    fn the_build_is_deterministic() {
        let entries = vec![
            dir("usr/share/doc", 0o755),
            file("usr/share/doc/readme.txt", b"hello", 0o644),
            file("usr/bin/tool", b"tool", 0o755),
            symlink("link", b"usr/bin/tool", 0o777),
        ];
        let first = build(&entries).expect("the image builds");
        let second = build(&entries).expect("the image builds");
        assert_eq!(first, second);
    }

    #[test]
    fn duplicate_paths_are_rejected() {
        let entries = vec![file("a", b"1", 0o644), file("a", b"2", 0o644)];
        let error = build(&entries).expect_err("the duplicate is rejected");
        assert!(error.contains("listed twice"), "{error}");
    }

    #[test]
    fn a_component_longer_than_255_bytes_is_rejected() {
        let name = format!("{}f", "n".repeat(NAME_MAX));
        let entries = vec![file(&name, b"x", 0o644)];
        let error = build(&entries).expect_err("the long component is rejected");
        assert!(error.contains("longer than"), "{error}");
    }

    #[test]
    fn a_path_with_an_empty_component_is_rejected() {
        let entries = vec![file("a//b", b"x", 0o644)];
        let error = build(&entries).expect_err("the empty component is rejected");
        assert!(error.contains("empty component"), "{error}");
    }

    #[test]
    fn a_leading_or_trailing_slash_is_rejected() {
        let first = build(&[file("/a", b"x", 0o644)]).expect_err("the leading slash is rejected");
        assert!(first.contains("leading slash"), "{first}");
        let second = build(&[file("a/", b"x", 0o644)]).expect_err("the trailing slash is rejected");
        assert!(second.contains("trailing slash"), "{second}");
    }

    #[test]
    fn a_file_under_a_file_is_rejected() {
        let entries = vec![file("a", b"1", 0o644), file("a/b", b"2", 0o644)];
        let error = build(&entries).expect_err("the conflict is rejected");
        assert!(error.contains("passes through"), "{error}");
    }

    #[test]
    fn a_mode_carrying_file_type_bits_is_rejected() {
        let entries = vec![file("a", b"1", 0o100644)];
        let error = build(&entries).expect_err("the file-type bits are rejected");
        assert!(error.contains("file-type bits"), "{error}");
    }

    #[test]
    fn a_symlink_target_longer_than_4096_bytes_is_rejected() {
        let target = vec![b'/'; SYMLINK_TARGET_MAX + 1];
        let entries = vec![symlink("l", &target, 0o777)];
        let error = build(&entries).expect_err("the long target is rejected");
        assert!(error.contains("longer than"), "{error}");
    }

    #[test]
    fn the_reader_rejects_a_broken_superblock() {
        let entries = vec![file("a", b"1", 0o644)];
        let mut image = build(&entries).expect("the image builds");
        image[1] = b'x';
        let error = parse(&image).expect_err("the broken magic is rejected");
        assert!(error.contains("hsqs"), "{error}");
    }

    #[test]
    fn the_reader_rejects_a_corrupted_lookup_entry() {
        let entries = vec![file("a", b"1", 0o644), file("b", b"2", 0o644)];
        let mut image = build(&entries).expect("the image builds");
        let lt = read_u64(&image, 88).expect("lookup table") as usize;
        let first_chunk = read_u64(&image, lt).expect("first lookup chunk") as usize;
        image[first_chunk + 2] ^= 0x01;
        let error = parse(&image).expect_err("the corrupted entry is rejected");
        assert!(error.contains("lookup table entry"), "{error}");
    }
}
