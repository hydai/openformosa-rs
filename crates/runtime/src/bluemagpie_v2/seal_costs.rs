//! Isolated D84 test only. Copy next to seal.rs using prepare_magpie_lstm.py.
use super::*;
use std::hint::black_box;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        order: i32,
        ta: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
}

const METHODS: [&str; 7] = [
    "original",
    "gemv",
    "packed",
    "serial4",
    "serial16",
    "parallel4",
    "tiny",
];
const REPEATS: usize = 256;

fn project(method: &str, out: &mut [f32; G], hidden: &[f32; H], w: &[f32], packed: &[f32]) {
    let part = |(v, m): (&mut [f32], &[f32])| {
        let n = v.len();
        gemm(v, hidden, m, [1, n, H], [H, H, n], true, 1.);
    };
    match method {
        "original" => part((out, w)),
        "gemv" => {
            assert_eq!(w.len(), G * H);
            // SAFETY: G consecutive rows of H elements, unit strides. The output
            // array has G slots and exclusive access. Input length is exactly H.
            unsafe {
                cblas_sgemv(
                    101,
                    111,
                    G as i32,
                    H as i32,
                    1.,
                    w.as_ptr(),
                    H as i32,
                    hidden.as_ptr(),
                    1,
                    0.,
                    out.as_mut_ptr(),
                    1,
                )
            }
        }
        "packed" => gemm(out, hidden, packed, [1, G, H], [H, G, G], false, 1.),
        "serial4" | "serial16" => {
            let n = if method == "serial4" { H } else { H / 4 };
            out.chunks_mut(n).zip(w.chunks(n * H)).for_each(part);
        }
        "parallel4" => out
            .par_chunks_mut(H)
            .zip(w.par_chunks(H * H))
            .for_each(part),
        "tiny" => part((&mut out[..4], &w[..4 * H])),
        _ => unreachable!(),
    }
}

#[test]
#[ignore = "D84 local exported AudioSeal weights on macOS"]
fn seal_projection_costs() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
    let model = AudioSeal::cpu(&root.join("magpie-v2-seal"))?;
    let mut hidden = [0.; H];
    for (i, x) in hidden.iter_mut().enumerate() {
        *x = (i as f32 * 0.45).sin();
    }
    model.pool.install(|| {
        for key in [
            "enc.weight_hh_l0",
            "enc.weight_hh_l1",
            "dec.weight_hh_l0",
            "dec.weight_hh_l1",
        ] {
            let w = &model.weights[key];
            let mut packed = vec![0.; G * H];
            for (i, row) in w.as_chunks::<H>().0.iter().enumerate() {
                for (j, x) in row.iter().enumerate() {
                    packed[j * G + i] = *x
                }
            }
            let mut gold = [0.; G];
            let mut out = [0.; G];
            project("original", &mut gold, &hidden, w, &packed);
            for round in 0..=METHODS.len() {
                for k in 0..METHODS.len() {
                    let method = METHODS[(round + k) % METHODS.len()];
                    let n = if method == "tiny" { 4 } else { G };
                    let begin = Instant::now();
                    for _ in 0..REPEATS {
                        project(method, black_box(&mut out), black_box(&hidden), w, &packed);
                    }
                    let ns = begin.elapsed().as_nanos();
                    let mismatches = out[..n]
                        .iter()
                        .zip(&gold[..n])
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    if matches!(method, "original" | "serial4" | "serial16" | "parallel4") {
                        assert_eq!(mismatches, 0);
                    }
                    if round > 0 {
                        let result = serde_json::json!({
                            "key":key,"round":round,"method":method,
                            "repeats":REPEATS,"outputs":n,"ns":ns,"mismatch":mismatches
                        });
                        eprintln!("D84_COST {result}");
                    }
                }
            }
        }
    });
    Ok(())
}
