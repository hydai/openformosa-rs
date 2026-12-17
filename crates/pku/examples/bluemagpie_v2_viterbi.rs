//! Private bridge for the V2 Python host. No pointers are retained.
use openformosa_rs_pku::{MAX_NODES, Model};
use std::{panic::catch_unwind, ptr, slice};

/// Decode one PKU feature matrix. Returns zero on success. Output buffers
/// remain untouched on failure (1 framing, 2 invalid matrix, 3 panic).
///
/// # Safety
/// For the duration of this call the caller must keep the input arrays
/// initialized, immutable and readable at the specified lengths (offsets
/// has nodes+1 elements). Out must be writable for nodes bytes and score
/// for one f64. Output buffers must be exclusive and disjoint from inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_pku_v1(
    tags: u32,
    weights: *const f64,
    size: usize,
    offsets: *const u32,
    nodes: usize,
    ids: *const u32,
    count: usize,
    out: *mut u8,
    score: *mut f64,
) -> i32 {
    let model = match tags {
        5 => Model::Segmentation,
        35 => Model::Pos,
        _ => return 1,
    };
    if size != model.weights()
        || !(1..=MAX_NODES).contains(&nodes)
        || count > u32::MAX as usize
        || count > isize::MAX as usize / size_of::<u32>()
        || weights.is_null()
        || !weights.is_aligned()
        || offsets.is_null()
        || !offsets.is_aligned()
        || (count != 0 && (ids.is_null() || !ids.is_aligned()))
        || out.is_null()
        || score.is_null()
        || !score.is_aligned()
    {
        return 1;
    }
    let result = catch_unwind(|| {
        // SAFETY: bounds and alignment checked above. Caller owns the arrays
        // and guarantees their validity for the duration of the call.
        let (weights, offsets, ids) = unsafe {
            (
                slice::from_raw_parts(weights, size),
                slice::from_raw_parts(offsets, nodes + 1),
                if count == 0 {
                    &[]
                } else {
                    slice::from_raw_parts(ids, count)
                },
            )
        };
        model.decode(weights, offsets, ids)
    });
    match result {
        Ok(Ok(path)) => {
            // SAFETY: decode returned exactly one byte per node. Caller
            // guarantees non-overlapping, writable output buffers.
            unsafe {
                ptr::copy_nonoverlapping(path.tags.as_ptr(), out, nodes);
                score.write(path.score);
            }
            0
        }
        Ok(Err(_)) => 2,
        Err(_) => 3,
    }
}

/// The optional diagnostic callback borrows normalized nodes, offsets and IDs.
type Trace = extern "C" fn(*const u8, usize, *const u32, usize, *const u32, usize);

/// Extract PKU features and decode without sending sparse rows through Python.
/// Status codes match openformosa_pku_v1.
///
/// # Safety
/// The caller supplies valid, initialized, immutable weights, input bytes and
/// SHA-256 verified table at the declared lengths. The caller owns exclusive
/// disjoint output buffers for nodes bytes and one f64. The optional callback
/// must not mutate or retain buffers. No other thread may change the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn openformosa_pku_text_v1(
    tags: u32,
    weights: *const f64,
    size: usize,
    table: *const u8,
    bytes: usize,
    text: *const u8,
    length: usize,
    nodes: usize,
    out: *mut u8,
    score: *mut f64,
    trace: Option<Trace>,
) -> i32 {
    let model = match tags {
        5 => Model::Segmentation,
        35 => Model::Pos,
        _ => return 1,
    };
    if size != model.weights()
        || weights.is_null()
        || !weights.is_aligned()
        || table.is_null()
        || bytes != 31_435_831
        || text.is_null()
        || !(1..=MAX_NODES * 5).contains(&length)
        || !(1..=MAX_NODES).contains(&nodes)
        || out.is_null()
        || score.is_null()
        || !score.is_aligned()
    {
        return 1;
    }
    let result = catch_unwind(|| -> anyhow::Result<_> {
        // SAFETY: fixed table/model sizes and bounded length checked above.
        // The caller keeps all three buffers valid for this call.
        let (weights, table, text) = unsafe {
            (
                slice::from_raw_parts(weights, size),
                slice::from_raw_parts(table, bytes),
                slice::from_raw_parts(text, length),
            )
        };
        let rows = openformosa_rs_pku::features::extract(
            model,
            table,
            std::str::from_utf8(text)?,
            nodes,
            trace.is_some(),
        )?;
        let path = model.decode(weights, &rows.offsets, &rows.ids)?;
        if let Some(report) = trace {
            report(
                rows.normalized.as_ptr(),
                rows.normalized.len(),
                rows.offsets.as_ptr(),
                rows.offsets.len(),
                rows.ids.as_ptr(),
                rows.ids.len(),
            );
        }
        Ok(path)
    });
    match result {
        Ok(Ok(path)) => {
            // SAFETY: extract verified one row per node, and decode returned
            // one tag per row. Both outputs are exclusively owned by caller.
            unsafe {
                ptr::copy_nonoverlapping(path.tags.as_ptr(), out, nodes);
                score.write(path.score);
            }
            0
        }
        Ok(Err(_)) => 2,
        Err(_) => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_text_and_header_leave_outputs_untouched() {
        let w = vec![0.0; Model::Segmentation.weights()];
        let bytes = vec![0u8; 31_435_831];
        let mut score = -1.;
        let mut out = 0xff;
        for (input, size, expected) in [
            (&b"X"[..], 0, 1),
            (&b"\xff"[..], bytes.len(), 2),
            (&b"X"[..], bytes.len(), 2),
        ] {
            // SAFETY: the corrupt table and text still have their declared
            // lengths. The one-node outputs are valid and disjoint.
            let code = unsafe {
                openformosa_pku_text_v1(
                    5,
                    w.as_ptr(),
                    w.len(),
                    bytes.as_ptr(),
                    size,
                    input.as_ptr(),
                    input.len(),
                    1,
                    &mut out,
                    &mut score,
                    None,
                )
            };
            assert_eq!(code, expected);
            assert_eq!((score, out), (-1., 0xff));
        }
    }

    #[test]
    fn refuse_bad_frame_before_access() {
        let null = ptr::null();
        for (tags, n, nodes) in [
            (0, 0, 1),
            (35, Model::Pos.weights() - 1, 1),
            (5, Model::Segmentation.weights(), 0),
            (5, Model::Segmentation.weights(), MAX_NODES + 1),
            (5, Model::Segmentation.weights(), 1),
        ] {
            // SAFETY: these invalid frames must fail before any array access.
            let code = unsafe {
                openformosa_pku_v1(
                    tags,
                    null,
                    n,
                    ptr::null(),
                    nodes,
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            assert_eq!(code, 1);
        }
    }

    #[test]
    fn caller_output_is_atomic_and_empty_rows_are_valid() {
        let weights = vec![0.0; Model::Segmentation.weights()];
        let mut out = [0xff; 3];
        let mut score = -1.;
        for (offsets, status) in [([0, 1, 0, 0], 2), ([0, 0, 0, 0], 0)] {
            // SAFETY: all buffers have the declared lengths and are disjoint.
            // The null ID buffer has zero length.
            let got = unsafe {
                openformosa_pku_v1(
                    5,
                    weights.as_ptr(),
                    weights.len(),
                    offsets.as_ptr(),
                    3,
                    ptr::null(),
                    0,
                    out.as_mut_ptr(),
                    &mut score,
                )
            };
            assert_eq!(got, status);
            if status == 2 {
                assert_eq!(out, [0xff; 3]);
                assert_eq!(score, -1.);
            }
        }
        assert_eq!(out, [0, 4, 4]);
        assert_eq!(score, 2f64.exp());
    }
}
