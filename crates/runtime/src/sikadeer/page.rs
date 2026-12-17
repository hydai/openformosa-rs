//! Page reading and field checks follow the pinned SikaDeer readers. Keep
//! both readers' outputs so a caller can always audit an automatic choice.
use super::{Image, Model, Output, Task, layout, text::norm};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub use layout::Region;

#[derive(Serialize)]
pub struct Line {
    #[serde(flatten)]
    pub region: Region,
    pub vertical: bool,
    #[serde(flatten)]
    pub reading: Output,
}

#[derive(Serialize)]
pub struct Block {
    #[serde(flatten)]
    pub region: Region,
    pub lines: Vec<Line>,
}

#[derive(Serialize)]
pub struct Page {
    pub text: String,
    pub marked: String,
    pub blocks: Vec<Block>,
    pub fallback: Option<&'static str>,
    pub wall_ms: f64,
}

impl Model {
    pub fn page(&self, image: &Image, limit: usize) -> Result<Page> {
        let start = Instant::now();
        let plan = layout::plan(image)?;
        let mut blocks = vec![];
        for (area, rows, vertical) in plan.blocks {
            let task = if plan.fallback {
                Task::Text
            } else if vertical {
                Task::Vertical
            } else {
                Task::Line
            };
            let mut lines = vec![];
            for region in rows {
                let reading = self.read(&plan.image.crop(region.pixels)?, task, limit)?;
                lines.push(Line {
                    region,
                    vertical,
                    reading,
                });
            }
            blocks.push(Block {
                region: area,
                lines,
            });
        }
        let join = |get: fn(&Output) -> &str| {
            blocks
                .iter()
                .map(|b| {
                    b.lines
                        .iter()
                        .map(|l| get(&l.reading))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .collect::<Vec<_>>()
                .join("\n\n")
        };
        Ok(Page {
            text: join(|r| &r.text),
            marked: join(|r| &r.marked),
            blocks,
            fallback: plan.fallback.then_some("text"),
            wall_ms: start.elapsed().as_secs_f64() * 1000.,
        })
    }

    pub fn form(&self, image: &Image, limit: usize) -> Result<Form> {
        let start = Instant::now();
        let raw = self.read(image, Task::Kv, limit)?;
        let (status, mut data) = parse_fields(&raw.decoder_text);
        let mut checks = vec![];
        let mut page = None;
        if let Some(fields) = &mut data {
            let p = self.page(image, limit)?;
            checks = check_fields(fields, &p);
            page = Some(p);
        }
        Ok(Form {
            raw,
            status,
            data,
            checks,
            page,
            wall_ms: start.elapsed().as_secs_f64() * 1000.,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fields {
    pub schema_version: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "title"
    )]
    pub title: Option<String>,
    pub fields: Vec<Field>,
}

// The optional title must be a string if present, including on repair.
fn title<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub key: String,
    pub value: String,
    pub source: String,
    pub bbox: [u16; 4],
}

#[derive(Serialize)]
pub struct Check {
    pub key: String,
    pub value: String,
    pub model_source: String,
    pub status: &'static str,
    pub marked: String,
}

#[derive(Serialize)]
pub struct Form {
    pub raw: Output,
    pub status: &'static str,
    pub data: Option<Fields>,
    pub checks: Vec<Check>,
    pub page: Option<Page>,
    pub wall_ms: f64,
}

fn validated(s: &str) -> Option<Fields> {
    let f: Fields = serde_json::from_str(s).ok()?;
    (f.schema_version == "twocr_v1"
        && f.fields.iter().all(|x| {
            x.bbox.iter().all(|&n| n <= 999)
                && matches!(
                    x.source.as_str(),
                    "printed" | "handwritten" | "mixed" | "stamp" | "unknown"
                )
        }))
    .then_some(f)
}

pub(super) fn parse_fields(s: &str) -> (&'static str, Option<Fields>) {
    if let Some(data) = validated(s) {
        return ("valid", Some(data));
    }
    for (cut, _) in s.rmatch_indices("},{") {
        if let Some(data) = validated(&format!("{}}}]}}", &s[..cut])) {
            return ("repaired", Some(data));
        }
    }
    ("invalid", None)
}

fn close(value: &[char], line: &str) -> bool {
    let allowed = value.len() / 6;
    if line.is_empty() || value.len().abs_diff(line.chars().count()) > allowed {
        return false;
    }
    let mut row: Vec<_> = (0..=value.len()).collect();
    for (i, c) in line.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &v) in value.iter().enumerate() {
            let d = (diagonal + usize::from(v != c)).min(row[j].min(row[j + 1]) + 1);
            diagonal = std::mem::replace(&mut row[j + 1], d);
        }
    }
    row[value.len()] <= allowed
}

pub(super) fn check_fields(data: &mut Fields, page: &Page) -> Vec<Check> {
    let lines: Vec<_> = page
        .blocks
        .iter()
        .flat_map(|b| b.lines.iter().map(|l| norm(&l.reading.text)))
        .collect();
    check_lines(data, &lines)
}

fn check_lines(data: &mut Fields, lines: &[String]) -> Vec<Check> {
    let all = lines.join("");
    data.fields
        .iter_mut()
        .map(|f| {
            let v = norm(&f.value);
            let chars: Vec<_> = v.chars().collect();
            let status = if v.is_empty() {
                "empty"
            } else if all.contains(&v) || lines.iter().any(|line| close(&chars, line)) {
                "confirmed"
            } else {
                "flagged"
            };
            let marked = if status == "flagged" {
                format!("⟦{}|?⟧", f.value)
            } else {
                f.value.clone()
            };
            Check {
                key: f.key.clone(),
                value: f.value.clone(),
                model_source: std::mem::replace(&mut f.source, "unknown".into()),
                status,
                marked,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const ONE: &str = r#"{"schema_version":"twocr_v1","fields":[{"key":"標題","value":"abc１２３","source":"printed","bbox":[1,3,40,999]}]}"#;
    #[test]
    fn schema_and_repair() {
        assert_eq!(parse_fields(ONE).0, "valid");
        assert_eq!(
            parse_fields(&ONE.replace("}]}", "},{\"key\":\"截")).0,
            "repaired"
        );
        for (a, b) in [
            ("twocr_v1", "v2"),
            ("999", "1000"),
            ("printed", "bogus"),
            ("\"key\"", "\"oops\""),
            ("\"fields\"", "\"title\":null,\"fields\""),
        ] {
            assert_eq!(parse_fields(&ONE.replace(a, b)).0, "invalid");
        }
    }
    #[test]
    fn checks_preserve_raw_source() {
        for (line, status) in [
            ("zabc123", "confirmed"),
            ("abc124", "confirmed"),
            ("abc145", "flagged"),
        ] {
            let mut data = parse_fields(ONE).1.unwrap();
            let c = check_lines(&mut data, &[line.to_owned()]);
            assert_eq!(c[0].status, status);
            assert_eq!(c[0].model_source, "printed");
            assert_eq!(data.fields[0].source, "unknown");
            data.fields[0].value.clear();
            assert_eq!(check_lines(&mut data, &[])[0].status, "empty");
        }
    }
}
