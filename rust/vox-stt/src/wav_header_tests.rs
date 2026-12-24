use std::io::{Read, Seek, Write};

use super::*;

const PCM_BYTES: u32 = 8;

fn wav(riff_size: u32, data_size: u32, block_align: u16, body: &[u8]) -> Vec<u8> {
    let mut bytes = b"RIFF".to_vec();
    bytes.extend_from_slice(&riff_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&[16, 0, 0, 0, 1, 0, 1, 0]);
    bytes.extend_from_slice(&16_000_u32.to_le_bytes());
    bytes.extend_from_slice(&32_000_u32.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&[16, 0]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_size.to_le_bytes());
    bytes.extend_from_slice(body);
    bytes
}

fn sizes(bytes: &[u8]) -> (u32, u32) {
    let field = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    (field(4), field(40))
}

fn body() -> Vec<u8> {
    vec![1; PCM_BYTES as usize]
}

#[test]
fn placeholder_sizes_become_the_sizes_the_bytes_hold() {
    let bytes = wav(u32::MAX, u32::MAX, 2, &body());
    let completed = complete_wav_sizes(&bytes);
    assert_eq!(sizes(&completed), (bytes.len() as u32 - 8, PCM_BYTES));
    assert_eq!(completed[..4], bytes[..4]);
    assert_eq!(completed[8..40], bytes[8..40]);
    assert_eq!(completed[44..], bytes[44..]);
}

#[test]
fn overlong_sizes_are_clamped_to_the_file() {
    let bytes = wav(10_000, 9_000, 2, &body());
    assert_eq!(
        sizes(&complete_wav_sizes(&bytes)),
        (bytes.len() as u32 - 8, PCM_BYTES)
    );
}

#[test]
fn a_trailing_partial_frame_is_excluded_from_the_data_size() {
    let mut partial = body();
    partial.push(7);
    let bytes = wav(u32::MAX, u32::MAX, 2, &partial);
    assert_eq!(
        sizes(&complete_wav_sizes(&bytes)),
        (bytes.len() as u32 - 8, PCM_BYTES)
    );
}

#[test]
fn the_data_size_follows_the_frame_width_of_the_format() {
    let bytes = wav(u32::MAX, u32::MAX, 6, &body());
    assert_eq!(sizes(&complete_wav_sizes(&bytes)).1, 6);
}

#[test]
fn a_well_formed_wav_is_returned_unchanged() {
    let bytes = wav(36 + PCM_BYTES, PCM_BYTES, 2, &body());
    assert!(matches!(complete_wav_sizes(&bytes), Cow::Borrowed(_)));
    let mut with_trailing_chunk = wav(36 + PCM_BYTES + 8, PCM_BYTES, 2, &body());
    with_trailing_chunk.extend_from_slice(b"LIST\0\0\0\0");
    assert!(matches!(
        complete_wav_sizes(&with_trailing_chunk),
        Cow::Borrowed(_)
    ));
}

#[test]
fn anything_that_is_not_a_walkable_wav_is_returned_unchanged() {
    let zero_align = wav(u32::MAX, u32::MAX, 0, &body());
    let mut short_format = wav(u32::MAX, u32::MAX, 2, &body());
    short_format[16] = 15;
    let mut data_first = b"RIFF\xff\xff\xff\xffWAVEdata\xff\xff\xff\xff".to_vec();
    data_first.extend_from_slice(&body());
    let mut chunk_past_end = wav(u32::MAX, u32::MAX, 2, &body());
    chunk_past_end[16] = 255;
    let cases: [&[u8]; 8] = [
        b"",
        b"RIFF",
        b"OggS0000000000000000",
        b"RIFF\xff\xff\xff\xffWAVE",
        &zero_align,
        &short_format,
        &data_first,
        &chunk_past_end,
    ];
    for case in cases {
        assert!(matches!(complete_wav_sizes(case), Cow::Borrowed(_)));
    }
}

#[test]
fn chunks_before_data_are_skipped_including_their_padding() {
    let mut bytes = b"RIFF\xff\xff\xff\xffWAVE".to_vec();
    bytes.extend_from_slice(b"LIST\x03\0\0\0abc\0");
    bytes.extend_from_slice(&wav(0, 0, 2, &[])[12..44]);
    let data_size_at = bytes.len() - 4;
    bytes[data_size_at..].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes.extend_from_slice(&body());
    let completed = complete_wav_sizes(&bytes);
    assert_eq!(completed[4..8], (bytes.len() as u32 - 8).to_le_bytes());
    assert_eq!(
        completed[bytes.len() - 12..bytes.len() - 8],
        PCM_BYTES.to_le_bytes()
    );
}

#[test]
fn a_file_is_completed_in_place_only_when_it_needs_it() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&wav(u32::MAX, u32::MAX, 2, &body()))
        .unwrap();
    complete_wav_file_sizes(&file).unwrap();
    let mut bytes = Vec::new();
    file.rewind().unwrap();
    file.read_to_end(&mut bytes).unwrap();
    assert_eq!(sizes(&bytes), (bytes.len() as u32 - 8, PCM_BYTES));

    let well_formed = wav(36 + PCM_BYTES, PCM_BYTES, 2, &body());
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&well_formed).unwrap();
    let read_only = File::open(format!(
        "/proc/self/fd/{}",
        std::os::fd::AsRawFd::as_raw_fd(&file)
    ))
    .unwrap();
    complete_wav_file_sizes(&read_only).unwrap();
}
