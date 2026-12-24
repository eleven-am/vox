//! Completes the size fields of RIFF/WAVE headers that declare an unknown or
//! overlong length, such as the header of a WAV streamed before its length was
//! known, so a strict decoder reads the whole body.

use std::{
    borrow::Cow,
    fs::File,
    io::{self, ErrorKind},
    os::unix::fs::FileExt,
};

const RIFF_HEADER_BYTES: u64 = 12;
const CHUNK_HEADER_BYTES: u64 = 8;
const FORMAT_BLOCK_ALIGN_OFFSET: u64 = 12;
const MIN_FORMAT_BYTES: u32 = 16;
const MAX_CHUNKS: usize = 64;

/// Bytes addressable by offset: an in-memory message or an uploaded file.
trait Source {
    fn len(&self) -> io::Result<u64>;

    /// Fills `buffer` from `offset`, failing with `UnexpectedEof` past the end.
    fn read_exact_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()>;
}

impl Source for &[u8] {
    fn len(&self) -> io::Result<u64> {
        Ok(<[u8]>::len(self) as u64)
    }

    fn read_exact_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()> {
        usize::try_from(offset)
            .ok()
            .and_then(|start| self.get(start..)?.get(..buffer.len()))
            .map(|bytes| buffer.copy_from_slice(bytes))
            .ok_or(ErrorKind::UnexpectedEof.into())
    }
}

impl Source for &File {
    fn len(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }

    fn read_exact_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()> {
        FileExt::read_exact_at(*self, buffer, offset)
    }
}

/// One header field to overwrite with a little-endian `u32`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SizeFix {
    offset: u64,
    value: u32,
}

/// Returns `bytes` with a placeholder or overlong RIFF and `data` size
/// replaced by the sizes the bytes actually hold; every other byte, and any
/// input that is not a well-formed WAV header, is returned unchanged.
pub fn complete_wav_sizes(bytes: &[u8]) -> Cow<'_, [u8]> {
    let fixes = size_fixes(&bytes).unwrap_or_default();
    if fixes.is_empty() {
        return Cow::Borrowed(bytes);
    }
    let mut completed = bytes.to_vec();
    for fix in fixes {
        let start = fix.offset as usize;
        completed[start..start + 4].copy_from_slice(&fix.value.to_le_bytes());
    }
    Cow::Owned(completed)
}

/// Rewrites a placeholder or overlong RIFF and `data` size in `file` in
/// place, so the file must be open for writing; a file that needs no
/// completion is only read.
pub(crate) fn complete_wav_file_sizes(file: &File) -> io::Result<()> {
    for fix in size_fixes(&file)? {
        file.write_all_at(&fix.value.to_le_bytes(), fix.offset)?;
    }
    Ok(())
}

/// The corrections a RIFF/WAVE `source` needs, empty when it needs none or
/// is not a WAV with a walkable chunk list and a valid `fmt ` block.
fn size_fixes(source: &impl Source) -> io::Result<Vec<SizeFix>> {
    let length = source.len()?;
    let Some(walk) = walk_chunks(source, length)? else {
        return Ok(Vec::new());
    };
    let mut fixes = Vec::new();
    let remaining = length - walk.data_body;
    let aligned = remaining - remaining % u64::from(walk.block_align);
    if walk.data_size == u32::MAX || u64::from(walk.data_size) > remaining {
        if let Ok(value) = u32::try_from(aligned) {
            fixes.push(SizeFix {
                offset: walk.data_body - 4,
                value,
            });
        }
    }
    let riff_size = u64::from(walk.riff_size);
    if walk.riff_size == u32::MAX || riff_size > length - 8 {
        if let Ok(value) = u32::try_from(length - 8) {
            fixes.push(SizeFix { offset: 4, value });
        }
    }
    Ok(fixes)
}

/// Where a WAV's `data` chunk body starts and how its sizes are declared.
struct Walk {
    riff_size: u32,
    block_align: u32,
    data_body: u64,
    data_size: u32,
}

/// Follows the chunks to `data`; `None` for a non-WAV, a chunk running past
/// the file, `data` before a valid `fmt `, or no `data` within [`MAX_CHUNKS`].
fn walk_chunks(source: &impl Source, length: u64) -> io::Result<Option<Walk>> {
    let mut riff = [0; RIFF_HEADER_BYTES as usize];
    if !read(source, &mut riff, 0)? || &riff[..4] != b"RIFF" || &riff[8..] != b"WAVE" {
        return Ok(None);
    }
    let riff_size = u32::from_le_bytes(riff[4..8].try_into().unwrap());
    let mut block_align = None;
    let mut offset = RIFF_HEADER_BYTES;
    for _ in 0..MAX_CHUNKS {
        let mut header = [0; CHUNK_HEADER_BYTES as usize];
        if !read(source, &mut header, offset)? {
            return Ok(None);
        }
        let size = u32::from_le_bytes(header[4..].try_into().unwrap());
        let body = offset + CHUNK_HEADER_BYTES;
        match &header[..4] {
            b"fmt " => {
                if size < MIN_FORMAT_BYTES {
                    return Ok(None);
                }
                let mut align = [0; 2];
                if !read(source, &mut align, body + FORMAT_BLOCK_ALIGN_OFFSET)? {
                    return Ok(None);
                }
                block_align = Some(u32::from(u16::from_le_bytes(align))).filter(|&a| a != 0);
            }
            b"data" => {
                return Ok(block_align.map(|block_align| Walk {
                    riff_size,
                    block_align,
                    data_body: body,
                    data_size: size,
                }));
            }
            _ => {}
        }
        offset = body + u64::from(size) + u64::from(size & 1);
        if offset > length {
            return Ok(None);
        }
    }
    Ok(None)
}

/// Reads exactly `buffer.len()` bytes at `offset`; `false` when the source
/// ends first.
fn read(source: &impl Source, buffer: &mut [u8], offset: u64) -> io::Result<bool> {
    match source.read_exact_at(buffer, offset) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
#[path = "wav_header_tests.rs"]
mod tests;
