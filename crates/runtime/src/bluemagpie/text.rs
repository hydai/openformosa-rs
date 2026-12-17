//! Punctuation, width and sentence packing for the pinned V1 text frontend.
use unicode_general_category::{GeneralCategory as G, get_general_category};
use unicode_normalization::UnicodeNormalization;

fn cjk(c: char) -> bool {
    matches!(c as u32,0x3400..=0x4dbf|0x4e00..=0x9fff|0xf900..=0xfaff|0x3040..=0x30ff|0xac00..=0xd7af)
}

pub fn normalize(s: &str) -> String {
    let raw: Vec<_> = s.nfc().collect();
    let east = raw.iter().any(|&c| cjk(c));
    let mut out = String::new();
    let mut space = false;
    let mut i = 0;
    while i < raw.len() {
        let prev = if i == 0 { '\0' } else { raw[i - 1] };
        let mut c = raw[i];
        i += 1;
        let next = raw.get(i).copied().unwrap_or_default();
        let choose = |a, b| if east { a } else { b };
        let digits = prev.is_numeric() && next.is_numeric();
        if c.is_whitespace() {
            space = true;
            continue;
        }
        if matches!(
            get_general_category(c),
            G::Control | G::Format | G::Unassigned | G::PrivateUse | G::Surrogate
        ) {
            continue;
        }
        if ('！'..='～').contains(&c) {
            let narrow = char::from_u32(c as u32 - 0xfee0).unwrap();
            if narrow.is_ascii_alphanumeric() {
                c = narrow;
            }
        }
        c = match c {
            '.' if raw[i..].starts_with(&['.', '.']) => {
                while raw.get(i) == Some(&'.') {
                    i += 1;
                }
                choose('。', '.')
            }
            '…' | '⋯' => choose('。', '.'),
            ',' | '，' | '﹐' | '､' if !digits => choose('，', ','),
            ',' | '，' | '﹐' | '､' => ',',
            '.' | '。' | '｡' | '．'
                if prev.is_ascii_alphanumeric() && next.is_ascii_alphanumeric() =>
            {
                '.'
            }
            '.' | '。' | '｡' | '．' => choose('。', '.'),
            ':' | '：' if digits || next == '/' => ':',
            ':' | '：' => choose('：', ':'),
            '?' | '？' | '﹖' => choose('？', '?'),
            '!' | '！' | '﹗' => choose('！', '!'),
            ';' | '；' => choose('；', ';'),
            '“' | '”' | '„' | '＂' => '"',
            '‘' | '’' | '＇' => '\'',
            '（' => '(',
            '）' => ')',
            '［' => '[',
            '］' => ']',
            'ㄅ'..='ㄩ' => {
                "波坡摸佛得特呢了哥科喝基欺希知吃師日資雌思啊喔鵝欸哀欸凹歐安恩昂鞥兒衣烏迂"
                    .chars()
                    .nth(c as usize - 'ㄅ' as usize)
                    .unwrap()
            }
            _ if matches!(c as u32,0x3100..=0x312f|0x31a0..=0x31bf) || "ˊˇˋ˙".contains(c) => {
                continue;
            }
            _ => c,
        };
        let last = out.chars().next_back().unwrap_or_default();
        if space
            && !out.is_empty()
            && !"，。！？；：、,.!?;:".contains(c)
            && !"，。！？；：、".contains(last)
        {
            out.push(' ');
        }
        space = false;
        if c == last && "，,、。.！？!?".contains(c) {
            continue;
        }
        if "!?！？".contains(c) && "!?！？".contains(last) {
            if "？?".contains(c) {
                out.pop();
                out.push(c);
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub(super) fn split(s: &str, max: usize) -> Vec<String> {
    if s.chars().count() <= max {
        return vec![s.to_owned()];
    }
    let mut current = String::new();
    let mut chunks = vec![];
    for sentence in s.split_inclusive(|c| "。！？!?；;".contains(c)) {
        let chars: Vec<_> = sentence.trim().chars().collect();
        let mut rest = &chars[..];
        while !rest.is_empty() {
            let min_chars = max.min(12);
            let mut cut = rest.len();
            if cut > max {
                let soft = rest[..=max]
                    .iter()
                    .rposition(|c| "，,、；;：: ".contains(*c));
                cut = match soft {
                    Some(i) if i >= min_chars => i + usize::from(rest[i] != ' '),
                    _ => max,
                };
                if rest.len() > cut && rest.len() - cut < min_chars && rest.len() >= 2 * min_chars {
                    cut = rest.len() - min_chars;
                }
            }
            let piece: String = rest[..cut].iter().collect();
            let piece = piece.trim();
            if !current.is_empty() && current.chars().count() + piece.chars().count() > max {
                chunks.push(std::mem::take(&mut current));
            }
            current.push_str(piece);
            rest = &rest[cut..];
            while rest.first() == Some(&' ') {
                rest = &rest[1..];
            }
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

pub(super) fn pause(s: &str) -> usize {
    match s.chars().next_back() {
        Some('，' | ',' | '、') => 7200,
        Some('；' | ';' | '：' | ':') => 11040,
        Some('。' | '！' | '？' | '.' | '!' | '?') => 16800,
        _ => 12000,
    }
}

#[test]
fn fixture_text() {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/bluemagpie/v1/reference.json"
    ))
    .unwrap();
    for c in reference["inputs"].as_array().unwrap() {
        let s = normalize(c["text"].as_str().unwrap());
        assert_eq!(s, c["normalized"]);
        assert_eq!(serde_json::json!(split(&s, 12)), c["chunks"]);
    }
    assert_eq!(pause("第二句。"), 16800);
}
