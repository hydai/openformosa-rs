//! D94. Keep normal buffers intact. Layer views are used only for read-only
//! V2 embedding and projection inputs, never for Storage writes or scratch.
use super::*;
use crate::graph::is_text_matrix;
use std::collections::BTreeMap;

pub(super) struct View {
    pub resource: Handle<dyn MTLBuffer>,
    pub offset: usize,
}

fn advance(at: usize, bytes: usize) -> Result<usize> {
    ensure!(
        bytes > 0 && at.is_multiple_of(256) && bytes.is_multiple_of(256),
        "unaligned or empty V2 matrix"
    );
    at.checked_add(bytes).context("layer extent overflow")
}

pub(super) fn build(
    engine: &Metal,
    artifact: &crate::Artifact,
    weights: &mut HashMap<String, Buffer>,
) -> Result<()> {
    ensure!(
        engine.packed.is_some() && cfg!(target_endian = "little"),
        "expected packed text"
    );
    let mut layers = BTreeMap::<usize, Vec<(&str, &[u8])>>::new();
    let mut embedded = false;
    for (name, tensor) in artifact.tensor_views().filter(|(n, _)| is_text_matrix(n)) {
        let bytes = tensor.bf16_matrix()?;
        let w = weights.get_mut(name).context("missing direct matrix")?;
        ensure!(
            w.1.is_none() && w.0.length() == bytes.len(),
            "wrong direct matrix extent"
        );
        advance(0, bytes.len())?;
        if name == "model.embed_tokens.weight" {
            w.1 = Some(View {
                resource: w.0.clone(),
                offset: 0,
            });
            embedded = true;
        } else {
            let (id, _) = name
                .strip_prefix("model.layers.")
                .and_then(|n| n.split_once('.'))
                .context("invalid text projection name")?;
            layers.entry(id.parse()?).or_default().push((name, bytes));
        }
    }
    ensure!(
        embedded && layers.len() == crate::LAYERS,
        "unexpected V2 matrix groups"
    );
    for (id, mut matrices) in layers {
        ensure!(
            id < crate::LAYERS && matrices.len() == if id % 4 == 3 { 9 } else { 7 },
            "unexpected V2 layer shape"
        );
        matrices.sort_unstable_by_key(|&(name, _)| name);
        let len = matrices
            .iter()
            .try_fold(0, |at, (_, b)| advance(at, b.len()))?;
        let buffer = engine
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .context("cannot allocate shared layer")?;
        ensure!(buffer.length() == len, "wrong layer size");
        let mut offset = 0;
        for (name, bytes) in matrices {
            let end = advance(offset, bytes.len())?;
            ensure!(end <= len, "layer view out of range");
            // SAFETY: freshly allocated, idle shared storage. The immutable
            // verified source map is distinct. Each checked slice is written
            // exactly once, before the graph can submit any commands.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buffer.contents().cast::<u8>().as_ptr().add(offset),
                    bytes.len(),
                );
            }
            weights.get_mut(name).unwrap().1 = Some(View {
                resource: buffer.clone(),
                offset,
            });
            offset = end;
        }
        ensure!(offset == len, "incomplete V2 layer");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn alignment_and_bounds() -> Result<()> {
        assert_eq!(advance(256, 512)?, 768);
        for (start, len) in [(0, 0), (1, 256), (0, 255), (usize::MAX - 255, 256)] {
            assert!(advance(start, len).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "pinned V2 snapshot and Metal"]
    fn matrix_bytes() -> Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.local/barbet-sft-25f6d3f");
        let artifact = crate::Artifact::v2_encoder(&root)?;
        let engine = Metal::mixed_text(true)?;
        let mut w = HashMap::new();
        for (name, t) in artifact.tensor_views().filter(|(n, _)| is_text_matrix(n)) {
            w.insert(
                name.to_owned(),
                engine.upload_bf16_matrix(t.bf16_matrix()?)?,
            );
        }
        build(&engine, &artifact, &mut w)?;
        let mut groups = BTreeMap::<usize, Vec<Range<usize>>>::new();
        let mut bytes = 0;
        for (name, t) in artifact.tensor_views().filter(|(n, _)| is_text_matrix(n)) {
            let src = t.bf16_matrix()?;
            let Buffer(original, view) = &w[name];
            let view = view.as_ref().unwrap();
            let end = advance(view.offset, src.len())?;
            let group = groups
                .entry(Retained::as_ptr(&view.resource) as usize)
                .or_default();
            assert!(group.iter().all(|r| r.end <= view.offset || r.start >= end));
            group.push(view.offset..end);
            for (resource, at) in [(original, 0), (&view.resource, view.offset)] {
                assert!(advance(at, src.len())? <= resource.length());
                // SAFETY: the held buffers are fully initialized and idle,
                // and the preceding bounds check includes the view offset.
                let data = unsafe {
                    std::slice::from_raw_parts(
                        resource.contents().cast::<u8>().as_ptr().add(at),
                        src.len(),
                    )
                };
                assert!(data == src, "{name} offset {at}");
            }
            bytes += src.len();
        }
        assert_eq!((w.len(), groups.len(), bytes), (218, 30, 2_237_128_704));
        eprintln!(
            "{} matrices, {} groups, {bytes} bytes equal",
            w.len(),
            groups.len()
        );
        Ok(())
    }
}
