use super::*;
use crate::sha256;
use serde_json::{Value, json};
use std::{fs, io::Write, path::PathBuf};

pub(super) struct Trace {
    pub f: vision::Features,
    pub ct: Option<ctc::Reading>,
    pub ids: Vec<u32>,
    pub first: Vec<f32>,
    pub suffix: Vec<u32>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn folder() -> PathBuf {
    std::env::var_os("SIKADEER_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join(".local/deer-v1"))
}
fn u32s(v: &[u32]) -> String {
    sha256(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
}
fn pixels(x: &image::Prepared) -> String {
    sha256(
        &x.pixels
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}
fn input(c: &Value) -> Result<Image> {
    if let Some(file) = c["file"].as_str() {
        Image::open(&root().join(".local/sikadeer-ocr/examples").join(file))
    } else {
        let [h, w]: [usize; 2] = serde_json::from_value(c["original"].clone())?;
        Image::rgb(
            h,
            w,
            fs::read(folder().join(format!("{}.rgb", c["name"].as_str().unwrap())))?,
        )
    }
}
fn kind(c: &Value) -> Task {
    match c["mode"].as_str().unwrap() {
        "line" => Task::Line,
        "vertical" => Task::Vertical,
        "kv" => Task::Kv,
        "text" => Task::Text,
        _ => panic!(),
    }
}
fn reference() -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(
        folder().join("reference.json"),
    )?)?)
}

#[test]
#[ignore = "requires pinned JPEG and PyTorch fixtures"]
fn pixel_parity() -> Result<()> {
    let doc = reference()?;
    for c in doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .chain(doc["shapes"].as_array().unwrap())
    {
        let img = if c.get("name").is_some() {
            input(c)?
        } else {
            let [h, w]: [usize; 2] = serde_json::from_value(c["original"].clone())?;
            Image::rgb(
                h,
                w,
                (0..h * w * 3)
                    .map(|i| ((i / 3 % w) * 17 + (i / 3 / w) * 13 + i % 3 * 37) as u8)
                    .collect(),
            )?
        };
        let p = img.prepare()?;
        assert_eq!(c["rgb"], img.rgb_sha256(), "source {}", c["original"]);
        assert_eq!(c["fitted"], json!(p.size.fitted));
        assert_eq!(c["padded"], json!(p.size.padded));
        assert_eq!(c["resized"], p.resized, "resize {}", c["original"]);
        assert_eq!(c["normalized"], pixels(&p), "normalize {}", c["original"]);
    }
    Ok(())
}

fn compare(c: &Value, name: &str, x: &[f32]) -> Result<Value> {
    let info = &c["layers"][name];
    let file = folder().join(format!("{}.{name}", c["name"].as_str().unwrap()));
    let data = fs::read(file)?;
    ensure!(
        sha256(&data) == info["sha256"] && data.len() == 4 * x.len(),
        "fixture {name}"
    );
    let (mut peak, mut err, mut prob_peak, mut prob_err) = (0f32, 0f64, 0f32, 0f64);
    for (a, b) in x.iter().zip(data.as_chunks::<4>().0) {
        let reference = f32::from_le_bytes(*b);
        let diff = (a - reference).abs();
        if name == "ctc" {
            let p = (a.exp() - reference.exp()).abs();
            prob_peak = prob_peak.max(p);
            prob_err += f64::from(p).powi(2);
        }
        ensure!(diff.is_finite(), "nonfinite {name}");
        peak = peak.max(diff);
        err += f64::from(diff).powi(2);
    }
    let mut stats = json!({"count":x.len(),"max_abs":peak,"rmse":(err/x.len() as f64).sqrt()});
    if name == "ctc" {
        stats["probability"] = json!({"max_abs":prob_peak,"rmse":(prob_err/x.len() as f64).sqrt()});
    }
    Ok(stats)
}

fn create_model(backend: &str) -> Result<Model> {
    let dir = std::env::var_os("SIKADEER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join(".local/sikadeer-e6c04dc"));
    let snapshot = Snapshot::open(&dir)?;
    if backend == "cpu" {
        Model::cpu(snapshot)
    } else {
        Model::metal(
            snapshot,
            false,
            MetalOptions {
                tensor_ops: backend == "tensor",
                split_k: false,
            },
        )
    }
}

#[test]
#[ignore = "requires pinned SikaDeer checkpoint, reference outputs and Metal 4"]
fn full_parity() -> Result<()> {
    let doc = reference()?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    let path = folder().join(format!("native-{stamp}.jsonl"));
    eprintln!("output: {}", path.display());
    let mut output = fs::File::create_new(path)?;
    let mut errors = 0;
    for backend in ["cpu", "metal", "tensor"] {
        let model = create_model(backend)?;
        for c in doc["cases"].as_array().unwrap() {
            let image = input(c)?;
            let r = model.read(&image, kind(c), 2048)?;
            let t = &r.trace;
            let mut layers = json!({"conv":compare(c,"conv",&t.f.conv)?,"encoder":compare(c,"encoder",&t.f.grid)?,
                "visual":compare(c,"visual",&t.f.visual)?,"first":compare(c,"first",&t.first)?});
            let mut result = json!({"text":sha256(r.text.as_bytes()),"marked":sha256(r.marked.as_bytes()),"decoder":sha256(r.decoder_text.as_bytes()),
                "ids":u32s(&t.ids),"tokens":t.ids.len(),"suffix":t.suffix,"budget":r.metrics.budget,"stop":r.stop});
            if let Some(ct) = &t.ct {
                result["ctc"] = json!({"ids":u32s(&ct.ids),"text":sha256(ct.text.as_bytes()),"frames":ct.frames});
                layers["ctc"] = compare(c, "ctc", &ct.logp)?;
            }
            let bad: Vec<_> = result
                .as_object()
                .unwrap()
                .iter()
                .filter(|(k, v)| c[*k] != **v)
                .map(|(k, _)| k)
                .collect();
            let numerical = layers.as_object().unwrap().values().all(|v| {
                v["max_abs"].as_f64().unwrap() <= 1e-3 && v["rmse"].as_f64().unwrap() <= 1e-4
            });
            let ok = bad.is_empty() && numerical;
            eprintln!(
                "{backend} {} {:.0}ms mismatches={bad:?} numeric={numerical}",
                c["name"], r.metrics.wall_ms
            );
            writeln!(
                output,
                "{}",
                json!({"name":c["name"],"backend":backend,"device":model.backend(),"geometry":r.geometry,"metrics":r.metrics,
                "layers":layers,"result":result,"ok":ok})
            )?;
            errors += usize::from(!ok);
        }
    }
    ensure!(errors == 0, "{errors} divergent OCR cases");
    Ok(())
}

#[test]
#[ignore = "isolated CTC with official vision features"]
fn isolated_ctc() -> Result<()> {
    let path = std::env::var_os("SIKADEER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join(".local/sikadeer-e6c04dc"));
    let snapshot = Snapshot::open(&path)?;
    let table = snapshot
        .vision
        .into_iter()
        .filter_map(|(k, v)| k.strip_prefix("ctc.").map(|s| (s.to_owned(), v)))
        .collect();
    let doc = reference()?;
    for c in doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["ctc"].is_object())
    {
        let name = c["name"].as_str().unwrap();
        let data = fs::read(folder().join(format!("{name}.encoder")))?;
        ensure!(
            sha256(&data) == c["layers"]["encoder"]["sha256"],
            "input feature hash"
        );
        let grid = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>();
        let image = input(c)?.prepare()?;
        let ct = ctc::read(
            &table,
            &snapshot.charset,
            &grid,
            &image,
            kind(c) == Task::Vertical,
        )?;
        let stats = compare(c, "ctc", &ct.logp)?;
        eprintln!("{name} {stats}");
        assert!(
            stats["max_abs"].as_f64().unwrap() <= 1e-3 && stats["rmse"].as_f64().unwrap() <= 1e-4
        );
        assert_eq!(u32s(&ct.ids), c["ctc"]["ids"]);
        assert_eq!(sha256(ct.text.as_bytes()), c["ctc"]["text"]);
    }
    Ok(())
}

#[test]
#[ignore = "real line vision features without running the decoder"]
fn line_features() -> Result<()> {
    let path = std::env::var_os("SIKADEER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join(".local/sikadeer-e6c04dc"));
    let snapshot = Snapshot::open(&path)?;
    let doc = reference()?;
    let mut errors = 0;
    for backend in ["cpu", "metal", "tensor"] {
        let (net, t): (Box<dyn Network>, _) = if backend == "cpu" {
            let (net, t) = Vision::new(crate::ops::cpu::Cpu, snapshot.vision.clone())?;
            (Box::new(net), t)
        } else {
            #[cfg(target_os = "macos")]
            {
                let (net, t) = Vision::new(
                    crate::ops::metal::Metal::vision(backend == "tensor")?,
                    snapshot.vision.clone(),
                )?;
                (Box::new(net), t)
            }
            #[cfg(not(target_os = "macos"))]
            continue;
        };
        for c in doc["cases"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["ctc"].is_object())
        {
            let img = input(c)?.prepare()?;
            let f = net.encode(&img)?;
            let ct = ctc::read(
                &t,
                &snapshot.charset,
                &f.grid,
                &img,
                kind(c) == Task::Vertical,
            )?;
            let stats = compare(c, "ctc", &ct.logp)?;
            eprintln!("{backend} {} {stats}", c["name"]);
            ensure!(u32s(&ct.ids) == c["ctc"]["ids"], "CTC IDs");
            errors += usize::from(
                stats["max_abs"].as_f64().unwrap() > 1e-3 || stats["rmse"].as_f64().unwrap() > 1e-4,
            );
        }
    }
    ensure!(errors == 0, "{errors} log-probability mismatches");
    Ok(())
}

#[test]
#[ignore = "compare original pixel crops before decoding a page"]
fn layout_parity() -> Result<()> {
    let pages: Value = serde_json::from_slice(&fs::read(folder().join("pages.json"))?)?;
    for c in reference()?["cases"].as_array().unwrap() {
        let example = &pages["cases"][c["name"].as_str().unwrap()];
        if example.is_null() {
            continue;
        }
        let p = layout::plan(&input(c)?)?;
        assert!(!p.fallback);
        let mut parts = vec![];
        for (i, (area, lines, v)) in p.blocks.iter().enumerate() {
            let block = &example["blocks"][i];
            assert_eq!(json!(area.bbox), block["bbox"], "block {i} {}", c["name"]);
            for (j, r) in lines.iter().enumerate() {
                assert_eq!(json!(r.bbox), block["lines"][j]["bbox"]);
                let img = p.image.crop(r.pixels)?;
                let item = &example["parts"][parts.len()];
                assert_eq!(img.rgb_sha256(), item["rgb"]);
                assert_eq!(item["vertical"], *v);
                parts.push(r);
            }
        }
        assert_eq!(parts.len(), example["parts"].as_array().unwrap().len());
        assert_eq!(p.blocks.len(), example["blocks"].as_array().unwrap().len());
    }
    Ok(())
}

#[test]
#[ignore = "requires SikaDeer, Metal and local PyTorch page fixtures"]
fn page_parity() -> Result<()> {
    let pages: Value = serde_json::from_slice(&fs::read(folder().join("pages.json"))?)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    let mut sink = fs::File::create_new(folder().join(format!("page-native-{stamp}.jsonl")))?;
    let model = create_model("metal")?;
    let mut errors = 0;
    for c in reference()?["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let oracle = &pages["cases"][name];
        if oracle.is_null() {
            continue;
        }
        let img = input(c)?;
        let mut extra = json!({});
        let p = if name == "form" {
            let form = model.form(&img, 2048)?;
            extra["status"] = json!(form.status);
            extra["raw"] = json!(sha256(form.raw.decoder_text.as_bytes()));
            extra["wall_ms"] = json!(form.wall_ms);
            extra["checked"]=json!(form.data.unwrap().fields.iter().zip(&form.checks).map(|(f,ch)|json!({
                "key":sha256(f.key.as_bytes()),"value":sha256(f.value.as_bytes()),"bbox":f.bbox,"status":ch.status
            })).collect::<Vec<_>>());
            form.page.unwrap()
        } else {
            model.page(&img, 2048)?
        };
        let mut blocks = vec![];
        let mut audit = vec![];
        for b in &p.blocks {
            let mut lines = vec![];
            for l in &b.lines {
                let r = &l.reading;
                lines.push(json!({"text":sha256(r.text.as_bytes()),"stop":r.stop,"vertical":l.vertical,"bbox":l.region.bbox}));
                audit.push(json!({"pixels":l.region.pixels,"decoder":sha256(r.decoder_text.as_bytes()),"ctc":r.ctc_text.as_ref().map(|x|sha256(x.as_bytes())),
                    "spans":r.uncertain.iter().map(|s|[s.start,s.end]).collect::<Vec<_>>()}));
            }
            blocks.push(json!({"bbox":b.region.bbox,"lines":lines}));
        }
        let result = json!({"text":sha256(p.text.as_bytes()),"marked":sha256(p.marked.as_bytes()),"blocks":blocks,"fallback":p.fallback});
        let bad: Vec<_> = result
            .as_object()
            .unwrap()
            .iter()
            .filter(|(k, v)| oracle[*k] != **v)
            .map(|(k, _)| k)
            .collect();
        let fields_ok = name != "form"
            || (extra["raw"] == c["decoder"]
                && extra["status"] == "valid"
                && extra["checked"] == oracle["checked"]);
        let ok = bad.is_empty() && fields_ok;
        eprintln!(
            "{name} {:.0}ms {} lines mismatches={bad:?} fields={fields_ok}",
            p.wall_ms,
            audit.len()
        );
        writeln!(
            sink,
            "{}",
            json!({"name":name,"device":model.backend(),"result":result,"form":extra,"audit":audit,"wall_ms":p.wall_ms,"ok":ok})
        )?;
        errors += usize::from(!ok);
    }
    ensure!(errors == 0, "{errors} divergent pages");
    Ok(())
}

#[test]
#[ignore = "requires pinned JPEG"]
fn exif_orientation() -> Result<()> {
    let bytes = fs::read(root().join(".local/sikadeer-ocr/examples/handwriting_line.jpg"))?;
    let plain = Image::decode(&bytes)?;
    // JPEG APP1 with a single EXIF orientation tag (6 = 90 degrees clockwise).
    let mut data = vec![255, 216, 255, 225, 0, 34];
    data.extend_from_slice(
        b"Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0",
    );
    data.extend_from_slice(&bytes[2..]);
    let turned = Image::decode(&data)?;
    assert_eq!((plain.w, plain.h), (turned.h, turned.w));
    for i in 0..plain.w * plain.h {
        let j = (i % plain.w) * plain.h + plain.h - 1 - i / plain.w;
        assert_eq!(plain.rgb[3 * i..3 * i + 3], turned.rgb[3 * j..3 * j + 3]);
    }
    Ok(())
}
