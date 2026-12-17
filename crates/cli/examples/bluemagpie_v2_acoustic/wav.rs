//! Optional WAV sink for the bound V2 worker. The caller selects one directory
//! at launch. A finalization request can only name a new file in that directory.
use anyhow::{Result, ensure};
use openformosa_rs_runtime::bluemagpie_v2::{acoustic::MAX_SEAL_SAMPLES, assembly::Marked};
use serde_json::Value;
use std::{
    ffi::OsString,
    io::Read,
    path::{Path, PathBuf},
};
#[path = "../../src/tts_v2/wav.rs"]
mod sink;

pub(super) struct Destination {
    path: PathBuf,
    expected: [usize; 3],
}

impl Destination {
    pub(super) fn read(dir: &Path, src: &mut impl Read, len: usize) -> Result<Self> {
        ensure!((1..=1024).contains(&len), "invalid V2 WAV name length");
        let mut meta = [0; 12];
        src.read_exact(&mut meta)?;
        let expected = std::array::from_fn(|i| {
            u32::from_le_bytes(meta[4 * i..4 * i + 4].try_into().unwrap()) as usize
        });
        let [count, pad, overflow] = expected;
        ensure!(
            (1..=MAX_SEAL_SAMPLES).contains(&count)
                && pad < count
                && overflow <= count
                && (pad == 0 || overflow == 0),
            "invalid V2 WAV timeline"
        );
        let mut name = vec![0; len];
        src.read_exact(&mut name)?;
        ensure!(!name.contains(&0), "invalid V2 WAV name");
        #[cfg(unix)]
        let name = {
            use std::os::unix::ffi::OsStringExt;
            OsString::from_vec(name)
        };
        #[cfg(not(unix))]
        let name = OsString::from(String::from_utf8(name)?);
        let leaf = Path::new(&name);
        ensure!(
            leaf.file_name() == Some(name.as_os_str())
                && leaf
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("wav")),
            "expected a WAV basename"
        );
        Ok(Self {
            path: dir.join(leaf),
            expected,
        })
    }

    pub(super) fn save(self, marked: &Marked) -> Result<Value> {
        ensure!(
            self.expected == [marked.samples.len(), marked.pad, marked.overflow]
                && marked.input != marked.output,
            "V2 marked WAV timeline or watermark mismatch"
        );
        sink::save(&self.path, marked)
    }
}

#[cfg(test)]
mod tests {
    use super::sink::{encode, publish};
    use super::*;
    use openformosa_rs_runtime::sha256;
    use openformosa_rs_runtime::wav::v2_pcm16 as pcm16;
    use std::{fs, io};
    use tempfile::tempdir;

    fn fixture(name: &str, samples: &[f32]) -> Result<()> {
        let cases: Value = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/bluemagpie-v2-wav.json"
        ))?;
        let expected = &cases["cases"][name];
        let f32_bytes: Vec<_> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        assert_eq!(sha256(&f32_bytes), expected["f32"], "{name} inputs");
        let (wav, peak, clipped) = encode(samples)?;
        assert_eq!(wav.len(), 44 + 2 * samples.len());
        assert_eq!(samples.len(), expected["samples"]);
        assert_eq!(wav.len(), expected["bytes"]);
        assert_eq!(sha256(&wav), expected["sha256"], "{name} WAV");
        assert_eq!(peak, 1.);
        assert_eq!(clipped, samples.iter().filter(|s| s.abs() == 1.).count());
        Ok(())
    }

    #[test]
    fn single_odd_saturation_and_half_steps() -> Result<()> {
        let step = 1_f32 / 32768.;
        let half = 1_f32 / 4294967296.;
        let samples = [
            -1.,
            1.,
            -0.5,
            0.5,
            -step,
            -step - half,
            -step + half,
            -half,
            0.,
            half,
            step - half,
            step,
            step + half,
            -1.5 * step,
            1.5 * step,
            -1.01 * step,
            1.01 * step,
        ];
        assert_eq!(pcm16(-1.), i16::MIN);
        assert_eq!(pcm16(1.), i16::MAX);
        assert_eq!(pcm16(-half), 0);
        assert_eq!(pcm16((-half).next_down()), -1);
        assert_eq!(pcm16(step - half), 1);
        assert_eq!(pcm16((step - half).next_down()), 0);
        fixture("single", &samples[..1])?;
        fixture("ties", &samples)
    }

    #[test]
    fn all_code_boundaries_and_capacity() -> Result<()> {
        let mut samples = Vec::with_capacity(MAX_SEAL_SAMPLES);
        for code in i16::MIN..=i16::MAX {
            let x = f32::from(code) / 32768.;
            samples.extend([x.next_down().max(-1.), x, x.next_up()]);
        }
        fixture("edges", &samples)?;
        let mut state = 37u32;
        while samples.len() < MAX_SEAL_SAMPLES {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            samples.push(state.wrapping_sub(1 << 31) as i32 as f32 / 2_147_483_648.);
        }
        fixture("capacity", &samples)
    }

    #[test]
    fn invalid_audio() {
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.01, -1.01] {
            assert!(encode(&[0.2, bad]).is_err());
        }
        assert!(encode(&[]).is_err());
        assert!(encode(&[-0.0, 0.0]).is_err());
        assert!(encode(&vec![0.1; MAX_SEAL_SAMPLES + 1]).is_err());
    }

    fn read(dir: &Path, name: &[u8], expected: [u32; 3]) -> Result<Destination> {
        let mut body: Vec<_> = expected.into_iter().flat_map(u32::to_le_bytes).collect();
        body.extend_from_slice(name);
        Destination::read(dir, &mut body.as_slice(), name.len())
    }

    #[test]
    fn rejects_paths_instead_of_filenames_and_invalid_counts() {
        let dir = Path::new("root");
        for name in [
            "",
            "../name.wav",
            "here/now.wav",
            "file.wav/",
            "/file.wav",
            "x\0.wav",
            "x.WAV.tmp",
            ".wav",
            "a.mp3",
        ] {
            assert!(read(dir, name.as_bytes(), [1, 0, 0]).is_err(), "{name:?}");
        }
        assert!(read(dir, &vec![b'a'; 1025], [1, 0, 0]).is_err());
        for e in [
            [0, 0, 0],
            [1, 1, 0],
            [3, 0, 4],
            [5, 1, 1],
            [MAX_SEAL_SAMPLES as u32 + 1, 0, 0],
        ] {
            assert!(read(dir, b"x.wav", e).is_err());
        }
        assert!(Destination::read(dir, &mut io::empty(), 5).is_err());
        assert!(
            Destination::read(
                dir,
                &mut [1_u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'x'].as_slice(),
                5
            )
            .is_err()
        );
    }

    #[test]
    fn mismatched_receipt_never_publishes() -> Result<()> {
        let root = tempdir()?;
        let marked = Marked {
            samples: vec![-1., 1.],
            input: "a".into(),
            output: "b".into(),
            pad: 0,
            overflow: 0,
            wall_ms: 1.,
        };
        for e in [[1, 0, 0], [2, 1, 0], [2, 0, 1]] {
            assert!(read(root.path(), b"a.wav", e)?.save(&marked).is_err());
        }
        let unmarked = Marked {
            output: marked.input.clone(),
            ..marked
        };
        assert!(
            read(root.path(), b"a.wav", [2, 0, 0])?
                .save(&unmarked)
                .is_err()
        );
        assert_eq!(fs::read_dir(root.path())?.count(), 0);
        Ok(())
    }

    #[test]
    fn refuses_late_collision_without_leaving_staging_files() -> Result<()> {
        let root = tempdir()?;
        let first = read(root.path(), "測 試.WAV".as_bytes(), [1, 0, 0])?;
        fs::write(&first.path, b"keep")?;
        assert!(publish(&first.path, b"replacement").is_err());
        assert_eq!(fs::read(&first.path)?, b"keep");
        let path = root.path().join("new.wav");
        publish(&path, b"complete")?;
        assert_eq!(fs::read(path)?, b"complete");
        assert_eq!(fs::read_dir(root.path())?.count(), 2);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn rejects_dangling_symlink_without_following_it() -> Result<()> {
        let root = tempdir()?;
        let path = root.path().join("out.wav");
        let missing = root.path().join("missing");
        std::os::unix::fs::symlink(&missing, &path)?;
        assert!(publish(&path, b"replacement").is_err());
        assert_eq!(fs::read_link(&path)?, missing);
        assert!(!missing.exists());
        assert_eq!(fs::read_dir(root.path())?.count(), 1);
        Ok(())
    }
}
