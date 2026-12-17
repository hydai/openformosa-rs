//! Private V2 bridge. Retain only validated immutable symbol tables and,
//! when requested, the presorted Mandarin rule shared by all readers.
use openformosa_rs_g2p::compose::{MAX_PROJECTED_BYTES, rmeps::MAX_LATTICE_BYTES};
use openformosa_rs_g2p::paths::{MAX_PATH_BYTES, PHONE_BYTES, Phones};
use openformosa_rs_g2p::reader::{ACOUSTIC_BYTES, Input, Inventory, ReadError, Reader};
use openformosa_rs_g2p::rule::RuleData;
use openformosa_rs_g2p::rule::{FST_BYTES, RULE_BYTES, Rule};
use openformosa_rs_g2p::syllable::{NeedTranscription, Syllables, TABLE_BYTES};
use openformosa_rs_g2p::{
    Alphabet, MAX_BYTES, MAX_GRAPH_BYTES, MAX_INTEGER_BYTES, MAX_PINYIN_BYTES, SYMBOL_BYTES,
    integer_pinyin,
};
use std::{panic::catch_unwind, slice, sync::OnceLock};

static ALPHABET: OnceLock<Alphabet> = OnceLock::new();
const INVALID: i32 = -1;
const DATA: i32 = -2;
const PANIC: i32 = -3;

/// Verify every input, including on a second initialization.
///
/// # Safety
/// The caller keeps the declared bytes readable and immutable during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_init_v1(table: *const u8, size: usize) -> i32 {
    if table.is_null() || size != SYMBOL_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: checked size, lifetime and readability provided by caller.
        let bytes = unsafe { slice::from_raw_parts(table, size) };
        let Ok(parsed) = Alphabet::load(bytes) else {
            return DATA;
        };
        // Concurrent successful calls necessarily validated the same table.
        ALPHABET.get_or_init(|| parsed);
        0
    })
    .unwrap_or(PANIC)
}

/// Positive result gives the byte length, zero means no retained graphemes.
/// -1 denotes invalid framing, -2 invalid data, missing setup or short space,
/// and -3 a caught panic.
///
/// # Safety
/// The caller must provide initialized, disjoint input and output regions
/// for the specified byte lengths. The input must remain readable and
/// immutable, and the output exclusively writable, throughout this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_word_v1(
    word: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if word.is_null() || out.is_null() || bytes > MAX_BYTES || capacity > MAX_GRAPH_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        let Some(table) = ALPHABET.get() else {
            return DATA;
        };
        // SAFETY: size limits above and caller's region guarantees.
        let (text, output) = unsafe {
            (
                slice::from_raw_parts(word, bytes),
                slice::from_raw_parts_mut(out, capacity),
            )
        };
        let Ok(text) = std::str::from_utf8(text) else {
            return DATA;
        };
        table
            .graph(text)
            .and_then(|g| g.write(output))
            .map_or(DATA, |n| n as i32)
    })
    .unwrap_or(PANIC)
}

/// Convert one integer spelling independently of the G2P model. Returns
/// the UTF-8 byte count, or the same negative statuses as the word bridge.
///
/// # Safety
/// The caller must provide initialized, disjoint input and output regions.
/// Input is immutable and output is exclusively writable during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_integer_v1(
    word: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if word.is_null() || out.is_null() || bytes > MAX_INTEGER_BYTES || capacity > MAX_PINYIN_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: lengths checked above and regions guaranteed by the caller.
        let (text, output) = unsafe {
            (
                slice::from_raw_parts(word, bytes),
                slice::from_raw_parts_mut(out, capacity),
            )
        };
        let Ok(text) = std::str::from_utf8(text) else {
            return DATA;
        };
        integer_pinyin(text, output).map_or(DATA, |n| n as i32)
    })
    .unwrap_or(PANIC)
}

static PHONES: OnceLock<Phones> = OnceLock::new();

/// Validate the fixed phone table on every call, even after initialization.
///
/// # Safety
/// The caller guarantees that the declared bytes are readable and immutable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_phones_v1(table: *const u8, size: usize) -> i32 {
    if table.is_null() || size != PHONE_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: size checked above, storage guaranteed by the caller.
        let Ok(table) = Phones::load(unsafe { slice::from_raw_parts(table, size) }) else {
            return DATA;
        };
        PHONES.get_or_init(|| table);
        0
    })
    .unwrap_or(PANIC)
}

/// Return the number of bytes written by Phones::write, or a negative error.
///
/// # Safety
/// The declared regions must be initialized, disjoint, and live throughout
/// the call. Input is immutable and the output buffer is exclusively writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_paths_v1(
    graph: *const u8,
    len: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if graph.is_null() || out.is_null() || len > MAX_PATH_BYTES || capacity > MAX_PATH_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        let Some(table) = PHONES.get() else {
            return DATA;
        };
        // SAFETY: bounds checked above. Caller guarantees the remaining invariants.
        let (bytes, reply) = unsafe {
            (
                slice::from_raw_parts(graph, len),
                slice::from_raw_parts_mut(out, capacity),
            )
        };
        table.write(bytes, reply).map_or(DATA, |n| n as i32)
    })
    .unwrap_or(PANIC)
}

/// Restore the validated presorted rule, without retaining any pointers.
///
/// # Safety
/// All declared regions are initialized and live throughout the call. The
/// output is exclusively writable and does not overlap any immutable input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_rule_v1(
    data: *const u8,
    bytes: usize,
    graphemes: *const u8,
    ng: usize,
    phones: *const u8,
    np: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if data.is_null()
        || graphemes.is_null()
        || phones.is_null()
        || out.is_null()
        || bytes != RULE_BYTES
        || ng != SYMBOL_BYTES
        || np != PHONE_BYTES
        || capacity != FST_BYTES
    {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: exact sizes checked above, lifetimes and disjointness guaranteed by caller.
        let (input, g, p, output) = unsafe {
            (
                slice::from_raw_parts(data, bytes),
                slice::from_raw_parts(graphemes, ng),
                slice::from_raw_parts(phones, np),
                slice::from_raw_parts_mut(out, capacity),
            )
        };
        Rule::load(input, g, p)
            .and_then(|r| r.write_fst(output))
            .map_or(DATA, |n| n as i32)
    })
    .unwrap_or(PANIC)
}

static RULE: OnceLock<RuleData> = OnceLock::new();

/// Copy the pinned rule once. Check all three inputs on every call.
///
/// # Safety
/// Each declared region must remain readable and immutable during this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_compose_init_v1(
    data: *const u8,
    bytes: usize,
    graphemes: *const u8,
    ng: usize,
    phones: *const u8,
    np: usize,
) -> i32 {
    if data.is_null()
        || graphemes.is_null()
        || phones.is_null()
        || bytes != RULE_BYTES
        || ng != SYMBOL_BYTES
        || np != PHONE_BYTES
    {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: callers guarantee readability and all sizes were checked.
        let (raw, g, p) = unsafe {
            (
                slice::from_raw_parts(data, bytes),
                slice::from_raw_parts(graphemes, ng),
                slice::from_raw_parts(phones, np),
            )
        };
        if RULE.get().is_some() {
            return Rule::load(raw, g, p).map_or(DATA, |_| 0);
        }
        let Ok(store) = RuleData::load(raw, g, p) else {
            return DATA;
        };
        let Ok(table) = Alphabet::load(g) else {
            return DATA;
        };
        ALPHABET.get_or_init(|| table);
        RULE.get_or_init(|| store);
        0
    })
    .unwrap_or(PANIC)
}

/// Return the projected byte count, or the required capacity with no write.
/// Zero indicates an empty spelling. A nonempty graph without a successful
/// path returns -4 so the host can report the release's composition error.
///
/// # Safety
/// The initialized regions must be valid for the declared sizes and disjoint.
/// The input is immutable and the output exclusively writable for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_project_v1(
    text: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    // SAFETY: the caller guarantees the buffer contract above.
    unsafe { compose(text, bytes, out, capacity, Stage::Project) }
}

/// Return the epsilon-free vector with the same status and retry protocol as
/// openformosa_g2p_project_v1. No intermediate graph crosses the FFI boundary.
///
/// # Safety
/// The input must be readable and the output exclusively writable for the
/// declared lengths, with no overlap between the two regions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_rmeps_v1(
    text: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    // SAFETY: the caller guarantees the buffer contract above.
    unsafe { compose(text, bytes, out, capacity, Stage::Remove) }
}

/// Return the packed D53 phone and score records for the one or two best
/// distinct strings. A short buffer receives no bytes and returns the required size.
/// -5 means the search exhausted its bounded work or storage.
///
/// # Safety
/// The input must be readable and the output exclusively writable for the
/// declared lengths, with no overlap between the two regions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_unique_v1(
    text: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    // SAFETY: the caller guarantees the buffer contract above.
    unsafe { compose(text, bytes, out, capacity, Stage::Unique) }
}

static INVENTORY: OnceLock<Inventory> = OnceLock::new();

/// Check the fixed acoustic inventory on every load, including repeated calls.
///
/// # Safety
/// The caller guarantees a readable, immutable buffer for the declared size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_inventory_v1(raw: *const u8, bytes: usize) -> i32 {
    if raw.is_null() || bytes != ACOUSTIC_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: length verified, readable memory guaranteed by the caller.
        let Ok(table) = Inventory::load(unsafe { slice::from_raw_parts(raw, bytes) }) else {
            return DATA;
        };
        INVENTORY.get_or_init(|| table);
        0
    })
    .unwrap_or(PANIC)
}

static SYLLABLES: OnceLock<Syllables> = OnceLock::new();

/// # Safety
/// The caller guarantees raw is readable and immutable for the given size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_syllables_v1(raw: *const u8, bytes: usize) -> i32 {
    if raw.is_null() || bytes != TABLE_BYTES {
        return INVALID;
    }
    catch_unwind(|| {
        // SAFETY: checked length, caller guarantees readability.
        let Ok(table) = Syllables::load(unsafe { slice::from_raw_parts(raw, bytes) }) else {
            return DATA;
        };
        SYLLABLES.get_or_init(|| table);
        0
    })
    .unwrap_or(PANIC)
}

/// Read an explicit token (0), or JSON [numbered, accented] (1) on -8.
/// Returns JSON [phones, homophone, search_bytes]. Other codes match read_v1.
///
/// # Safety
/// Input and output regions must be valid for their lengths and disjoint.
/// Input is immutable and output exclusively writable throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_syllable_v1(
    mode: u32,
    text: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if mode > 1
        || text.is_null()
        || out.is_null()
        || bytes == 0
        || bytes > MAX_BYTES
        || capacity > MAX_BYTES
    {
        return INVALID;
    }
    // SAFETY: lengths checked and caller guarantees readability and exclusivity.
    let (raw, output) = unsafe {
        (
            slice::from_raw_parts(text, bytes),
            slice::from_raw_parts_mut(out, capacity),
        )
    };
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (Some(table), Some(reader)) = (SYLLABLES.get(), shared_reader()) else {
            return DATA;
        };
        let reading = if mode == 0 {
            let Ok(token) = std::str::from_utf8(raw) else {
                return DATA;
            };
            table.read(token, &reader)
        } else {
            let Ok((numbered, accent)) = serde_json::from_slice::<(String, String)>(raw) else {
                return DATA;
            };
            table.resolve(&numbered, Some(&accent), &reader)
        };
        match reading {
            Ok(r) => {
                let Ok(reply) = serde_json::to_vec(&(r.phones, r.homophone, r.search_bytes)) else {
                    return DATA;
                };
                if reply.len() > MAX_BYTES {
                    return DATA;
                }
                if reply.len() <= output.len() {
                    output[..reply.len()].copy_from_slice(&reply);
                }
                reply.len() as i32
            }
            Err(e) if e.is::<NeedTranscription>() => -8,
            Err(e) => read_error(e),
        }
    }))
    .unwrap_or(PANIC)
}

fn shared_reader() -> Option<Reader<'static>> {
    Some(Reader {
        alphabet: ALPHABET.get()?,
        phones: PHONES.get()?,
        rule: RULE.get()?.view(),
        inventory: INVENTORY.get()?,
    })
}

fn read_error(e: anyhow::Error) -> i32 {
    if e.is::<openformosa_rs_g2p::compose::unique::SearchLimit>() {
        return -5;
    }
    match e.downcast_ref::<ReadError>() {
        Some(ReadError::NoPronunciation) => -4,
        Some(ReadError::Uncovered) => -6,
        Some(ReadError::OutsideInventory) => -7,
        None => DATA,
    }
}

/// Read one lower-case pinyin token (0) or an integer verbalization (1).
/// Returns D53 records or the required length on short capacity. -4 means
/// no pronunciation, -5 a search limit, -6 uncovered text, -7 a bad phone.
///
/// # Safety
/// Input and output regions must be valid for their lengths and disjoint.
/// Input is immutable and output exclusively writable throughout the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_g2p_read_v1(
    mode: u32,
    text: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if mode > 1
        || text.is_null()
        || out.is_null()
        || bytes > MAX_BYTES
        || (mode == 1 && bytes > MAX_INTEGER_BYTES)
        || capacity > MAX_PATH_BYTES
    {
        return INVALID;
    }
    catch_unwind(|| {
        let Some(reader) = shared_reader() else {
            return DATA;
        };
        // SAFETY: lengths checked and caller guarantees validity and disjointness.
        let (raw, output) = unsafe {
            (
                slice::from_raw_parts(text, bytes),
                slice::from_raw_parts_mut(out, capacity),
            )
        };
        let Ok(text) = std::str::from_utf8(raw) else {
            return DATA;
        };
        let input = if mode == 1 {
            Input::Integer(text)
        } else {
            Input::Pinyin(text)
        };
        match reader.write_or_size(input, output) {
            Ok(n) => n as i32,
            Err(e) => read_error(e),
        }
    })
    .unwrap_or(PANIC)
}

#[derive(Clone, Copy)]
enum Stage {
    Project,
    Remove,
    Unique,
}

unsafe fn compose(
    text: *const u8,
    bytes: usize,
    out: *mut u8,
    capacity: usize,
    stage: Stage,
) -> i32 {
    let limit = match stage {
        Stage::Project => MAX_PROJECTED_BYTES,
        Stage::Remove => MAX_LATTICE_BYTES,
        Stage::Unique => MAX_PATH_BYTES,
    };
    if text.is_null() || out.is_null() || bytes > MAX_BYTES || capacity > limit {
        return INVALID;
    }
    catch_unwind(|| {
        let (Some(table), Some(packed)) = (ALPHABET.get(), RULE.get()) else {
            return DATA;
        };
        // SAFETY: sizes checked above and caller guarantees valid regions.
        let (input, output) = unsafe {
            (
                slice::from_raw_parts(text, bytes),
                slice::from_raw_parts_mut(out, capacity),
            )
        };
        let Ok(s) = std::str::from_utf8(input) else {
            return DATA;
        };
        let Ok(word) = table.graph(s) else {
            return DATA;
        };
        if word.steps().is_empty() {
            return 0;
        }
        let Ok(graph) = packed.view().project(&word) else {
            return DATA;
        };
        let n = graph.byte_len();
        if n == 0 {
            return -4;
        }
        if !matches!(stage, Stage::Project) {
            let Ok(lattice) = graph.remove_epsilon() else {
                return DATA;
            };
            if matches!(stage, Stage::Unique) {
                let Some(phones) = PHONES.get() else {
                    return DATA;
                };
                let paths = match lattice.two_unique() {
                    Ok(paths) => paths,
                    Err(e) if e.is::<openformosa_rs_g2p::compose::unique::SearchLimit>() => {
                        return -5;
                    }
                    Err(_) => return DATA,
                };
                let mut raw = vec![0; paths.byte_len()];
                return paths
                    .write(&mut raw)
                    .and_then(|_| phones.write_or_size(&raw, output))
                    .map_or(DATA, |n| n as i32);
            }
            if lattice.byte_len() > capacity {
                return lattice.byte_len() as i32;
            }
            lattice.write(output).map_or(DATA, |n| n as i32)
        } else if n > capacity {
            n as i32
        } else {
            graph.write(output).map_or(DATA, |n| n as i32)
        }
    })
    .unwrap_or(PANIC)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;
    #[test]
    fn syllable_framing() {
        let x = b"x".as_ptr();
        let mut out = [0u8; 4];
        // SAFETY: invalid lengths and nulls must be rejected before access.
        unsafe {
            assert_eq!(openformosa_g2p_syllables_v1(x, 1), INVALID);
            assert_eq!(
                openformosa_g2p_syllables_v1(ptr::null(), TABLE_BYTES),
                INVALID
            );
            for (mode, text, n, size) in [
                (0, ptr::null(), 1, 1),
                (0, x, 0, 1),
                (2, x, 1, 1),
                (1, x, MAX_BYTES + 1, 1),
                (1, x, 1, MAX_BYTES + 1),
            ] {
                assert_eq!(
                    openformosa_g2p_syllable_v1(mode, text, n, out.as_mut_ptr(), size),
                    INVALID
                );
            }
            assert_eq!(
                openformosa_g2p_syllable_v1(0, x, 1, ptr::null_mut(), 1),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_syllable_v1(0, x, 1, out.as_mut_ptr(), 1),
                DATA
            );
        }
    }

    #[test]
    fn reader_framing() {
        let mut dst = [42u8; 8];
        // SAFETY: null and excessive lengths are rejected before slicing.
        unsafe {
            assert_eq!(
                openformosa_g2p_inventory_v1(ptr::null(), ACOUSTIC_BYTES),
                INVALID
            );
            assert_eq!(openformosa_g2p_inventory_v1(b"x".as_ptr(), 1), INVALID);
            for (mode, n, c) in [
                (2, 1, 8),
                (1, MAX_INTEGER_BYTES + 1, 8),
                (0, MAX_BYTES + 1, 8),
                (0, 1, MAX_PATH_BYTES + 1),
            ] {
                assert_eq!(
                    openformosa_g2p_read_v1(mode, b"x".as_ptr(), n, dst.as_mut_ptr(), c),
                    INVALID
                );
            }
            assert_eq!(
                openformosa_g2p_read_v1(0, ptr::null(), 0, dst.as_mut_ptr(), 8),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_read_v1(0, b"x".as_ptr(), 1, ptr::null_mut(), 0),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_read_v1(0, b"x".as_ptr(), 1, dst.as_mut_ptr(), 8),
                DATA
            );
        }
        assert_eq!(dst, [42; 8]);
    }

    #[test]
    fn unique_framing() {
        let mut buf = [4; 32];
        // SAFETY: invalid sizes and null regions must be rejected before access.
        unsafe {
            assert_eq!(
                openformosa_g2p_unique_v1(ptr::null(), 0, buf.as_mut_ptr(), buf.len()),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_unique_v1(b"a".as_ptr(), 1, ptr::null_mut(), 0),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_unique_v1(b"a".as_ptr(), 1, buf.as_mut_ptr(), MAX_PATH_BYTES + 1),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_unique_v1(b"a".as_ptr(), 1, buf.as_mut_ptr(), buf.len()),
                DATA
            );
        }
        assert_eq!(buf, [4; 32]);
    }
    #[test]
    fn compose_framing() {
        let mut buf = [9; 64];
        // SAFETY: valid buffers for non-null inputs. Null and invalid sizes
        // must be rejected before setup or writing.
        unsafe {
            assert_eq!(
                openformosa_g2p_compose_init_v1(ptr::null(), 0, ptr::null(), 0, ptr::null(), 0),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_rmeps_v1(ptr::null(), 0, buf.as_mut_ptr(), buf.len()),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_rmeps_v1(b"a".as_ptr(), 1, buf.as_mut_ptr(), buf.len()),
                DATA
            );
            assert_eq!(
                openformosa_g2p_rmeps_v1(b"a".as_ptr(), 1, buf.as_mut_ptr(), MAX_LATTICE_BYTES + 1),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_project_v1(ptr::null(), 0, buf.as_mut_ptr(), buf.len()),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_project_v1(b"a".as_ptr(), 1, buf.as_mut_ptr(), buf.len()),
                DATA
            );
        }
        assert_eq!(buf, [9; 64]);
    }

    #[test]
    fn rule_framing() {
        let mut out = [7; 64];
        // SAFETY: malformed sizes and null pointers are rejected before access.
        unsafe {
            assert_eq!(
                openformosa_g2p_rule_v1(
                    ptr::null(),
                    RULE_BYTES,
                    ptr::null(),
                    SYMBOL_BYTES,
                    ptr::null(),
                    PHONE_BYTES,
                    out.as_mut_ptr(),
                    64
                ),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_rule_v1(
                    b"a".as_ptr(),
                    1,
                    b"b".as_ptr(),
                    1,
                    b"c".as_ptr(),
                    1,
                    out.as_mut_ptr(),
                    64
                ),
                INVALID
            );
        }
        assert_eq!(out, [7; 64]);
    }

    #[test]
    fn path_framing_and_missing_table() {
        let mut out = [7; 64];
        // SAFETY: null and oversized arguments are rejected before access.
        unsafe {
            assert_eq!(openformosa_g2p_phones_v1(ptr::null(), PHONE_BYTES), INVALID);
            assert_eq!(
                openformosa_g2p_phones_v1([0; PHONE_BYTES].as_ptr(), PHONE_BYTES),
                DATA
            );
            for (p, n, cap) in [
                (ptr::null(), 0, 64),
                (b"a".as_ptr(), MAX_PATH_BYTES + 1, 64),
                (b"a".as_ptr(), 1, MAX_PATH_BYTES + 1),
            ] {
                assert_eq!(
                    openformosa_g2p_paths_v1(p, n, out.as_mut_ptr(), cap),
                    INVALID
                );
            }
            assert_eq!(
                openformosa_g2p_paths_v1(b"a".as_ptr(), 1, ptr::null_mut(), 0),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_paths_v1(b"a".as_ptr(), 1, out.as_mut_ptr(), 64),
                DATA
            );
        }
        assert_eq!(out, [7; 64]);
    }

    #[test]
    fn integer_framing_and_retry() {
        let word = "十二";
        let mut out = [9; MAX_PINYIN_BYTES];
        // SAFETY: overlong and null frames are rejected before pointer access.
        unsafe {
            for (p, n, cap, code) in [
                (ptr::null(), 0, 9, INVALID),
                (word.as_ptr(), MAX_INTEGER_BYTES + 1, 9, INVALID),
                (word.as_ptr(), 6, MAX_PINYIN_BYTES + 1, INVALID),
                ([255].as_ptr(), 1, 9, DATA),
                (word.as_ptr(), 6, 7, DATA),
            ] {
                assert_eq!(
                    openformosa_g2p_integer_v1(p, n, out.as_mut_ptr(), cap),
                    code
                );
                assert_eq!(out, [9; MAX_PINYIN_BYTES]);
            }
            assert_eq!(
                openformosa_g2p_integer_v1(word.as_ptr(), 6, out.as_mut_ptr(), 8),
                8
            );
        }
        assert_eq!(&out[..8], "shí'èr".as_bytes());
    }

    #[test]
    fn framing_and_corrupt_table() {
        let mut output = [8; 128];
        // SAFETY: null and excessive lengths are rejected before access.
        unsafe {
            assert_eq!(openformosa_g2p_init_v1(ptr::null(), SYMBOL_BYTES), INVALID);
            assert_eq!(
                openformosa_g2p_init_v1([0; SYMBOL_BYTES].as_ptr(), SYMBOL_BYTES),
                DATA
            );
            for (ptr, n, cap) in [
                (ptr::null(), 0, 128),
                (b"a".as_ptr(), MAX_BYTES + 1, 128),
                (b"a".as_ptr(), 1, MAX_GRAPH_BYTES + 1),
            ] {
                assert_eq!(
                    openformosa_g2p_word_v1(ptr, n, output.as_mut_ptr(), cap),
                    INVALID
                );
            }
            assert_eq!(
                openformosa_g2p_word_v1(b"a".as_ptr(), 1, ptr::null_mut(), 0),
                INVALID
            );
            assert_eq!(
                openformosa_g2p_word_v1([255].as_ptr(), 1, output.as_mut_ptr(), 128),
                DATA
            );
        }
        assert_eq!(output, [8; 128]);
    }
}
