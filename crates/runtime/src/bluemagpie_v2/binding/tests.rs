use super::*;

fn empty() -> Alignment {
    Alignment {
        ids: vec![],
        prefix: 0,
        phones: vec![],
        token: vec![],
        char_of: vec![],
        syl_of: vec![],
        timing_ids: vec![],
        ends: vec![],
    }
}

#[test]
fn onset_coda_and_vowelless_words() {
    let vowels = HashSet::from(["a".into(), "i".into()]);
    let run = |s: &str| {
        syllables(
            &s.chars().map(|c| c.to_string()).collect::<Vec<_>>(),
            &vowels,
        )
    };
    assert_eq!(run("tt"), [0, 0]);
    assert_eq!(run("tai"), [0, 0, 1]);
    assert_eq!(run("ani"), [0, 1, 1]);
    assert_eq!(run("aɻi"), [0, 1, 1]);
    assert_eq!(run("aŋi"), [0, 0, 1]);
    assert_eq!(run("anti"), [0, 0, 1, 1]);
    assert_eq!(run("aɻti"), [0, 0, 1, 1]);
    assert_eq!(run("attian"), [0, 1, 1, 1, 2, 2]);
}

#[test]
fn split_scalar_uses_last_token_except_tagged_taiwanese() {
    let offsets = [(0, 1), (1, 2), (1, 2), (1, 2), (2, 4)];
    assert_eq!(covered(&offsets, 1, false).unwrap(), 3);
    assert_eq!(covered(&offsets, 1, true).unwrap(), 1);
    assert_eq!(covered(&offsets, 3, false).unwrap(), 4);
    assert!(covered(&offsets, 4, false).is_err());
}

#[test]
fn independent_phone_fallbacks() -> Result<()> {
    let tables = Tables {
        score: HashMap::from([("nan_u322".into(), 44), ("en_AH".into(), 4)]),
        timing: HashMap::from([
            ("nan_u217".into(), 19),
            ("en_AH1".into(), 7),
            (SIL.into(), 1),
        ]),
        base: HashMap::from([("nan_u322".into(), "nan_u217".into())]),
        elasticity: HashMap::new(),
    };
    let mut a = empty();
    tables.append(&mut a, "nan_u322".into())?;
    tables.append(&mut a, "en_AH1".into())?;
    assert_eq!(a.timing_ids, [19, 7]);
    assert_eq!(a.phones, ["nan_u322", "en_AH"]);
    assert!(tables.append(&mut a, SIL.into()).is_err());
    assert!(tables.append(&mut a, "missing".into()).is_err());
    assert_eq!(unstress("nan_u321"), "nan_u321");
    Ok(())
}

#[test]
fn controls_follow_characters_and_whole_words() -> Result<()> {
    let tables = Tables {
        elasticity: HashMap::from([("a".into(), 0.75)]),
        score: HashMap::new(),
        timing: HashMap::new(),
        base: HashMap::new(),
    };
    let mut a = empty();
    a.phones = vec!["a".into(); 4];
    a.char_of = vec![(0, 1), (0, 1), (2, 6), (2, 6)];
    let mut req: Request = serde_json::from_value(serde_json::json!({
        "text":"早，word", "tag":"", "frontend":{"words":[],"prefix_token":1,"n_tokens":6,"lm_text":"早，word"},
        "pauses":[[0,2],[1,3],[4,10],[6,4]], "tail":30,
        "spans":[{"a":1,"b":2,"ticks":null,"rate":1.0,"emph":1},{"a":3,"b":4,"ticks":18,"rate":1.0,"emph":2}]
    }))?;
    let timeline = |r: &Request| r.timeline(&a, &tables, &[0, 3, 4, 5, 6], &[0; 5]);
    let p = timeline(&req)?;
    assert_eq!(p.punct, [false, true, false, false]);
    assert_eq!(p.pauses, [(0, 2), (2, 3), (2, 10), (4, 4)]);
    assert_eq!(p.natural, [3, 4, 5, 6]);
    assert_eq!(p.spans.len(), 1);
    assert_eq!(p.spans[0].idx, [2, 3]);
    req.pauses.push((7, 100));
    assert!(timeline(&req).is_err());
    Ok(())
}

#[test]
#[ignore = "requires local V2 tables and the generated Python prosody probes"]
fn release_vowels_syllables_and_rows() -> Result<()> {
    #[derive(Deserialize)]
    struct Probe {
        vowels: HashSet<String>,
        rows: Vec<(String, usize, u32)>,
        sequences: Vec<(Vec<usize>, Vec<usize>)>,
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.local");
    let t = Tables::load(&root.join("magpie-v2-binding"))?;
    let path = std::env::var_os("MAGPIE_PROSODY")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| root.join("magpie-binding/prosody.json"));
    let reference: Probe = serde_json::from_slice(&fs::read(path)?)?;
    let vowels = t.vowels();
    assert_eq!(vowels, reference.vowels);
    assert_eq!(reference.rows.len(), 412);
    for (phone, score, timing) in &reference.rows {
        let mut a = empty();
        t.append(&mut a, phone.clone())?;
        assert_eq!(a.timing_ids, [*timing]);
        assert_eq!(t.score[&a.phones[0]], *score);
    }
    assert_eq!(reference.sequences.len(), 4096);
    for (i, (ids, expected)) in reference.sequences.into_iter().enumerate() {
        let p: Vec<_> = ids
            .into_iter()
            .map(|k| reference.rows[k].0.clone())
            .collect();
        assert_eq!(syllables(&p, &vowels), expected, "sequence {i}");
    }
    Ok(())
}
