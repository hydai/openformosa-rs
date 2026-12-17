use super::ctc::Reading;
use serde::Serialize;
use unicode_normalization::UnicodeNormalization;

pub(super) fn trim_loop(ids: &mut Vec<u32>) -> bool {
    let n = ids.len();
    for period in 1..=48.min(n / 4) {
        let reps = 4.max(24usize.div_ceil(period));
        let mut count = 1;
        while (count + 1) * period <= n
            && ids[n - (count + 1) * period..n - count * period] == ids[n - period..]
        {
            count += 1;
        }
        if count >= reps {
            ids.truncate(n - (count - 1) * period);
            return true;
        }
    }
    false
}

pub(super) fn norm(s: &str) -> String {
    s.nfkc().filter(|c| !c.is_whitespace()).collect()
}

#[derive(Serialize, Debug)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub llm: String,
    pub ctc: String,
    pub low: bool,
    pub pick: Option<&'static str>,
}
pub(super) struct Review {
    pub text: String,
    pub marked: String,
    pub spans: Vec<Span>,
    pub agreement: Option<f64>,
    pub fallback: Option<&'static str>,
}

fn positions(s: &str, a: &[char]) -> (Vec<char>, Vec<usize>) {
    let chars: Vec<_> = s.trim().chars().collect();
    let mut pos = vec![];
    for (i, c) in chars.iter().enumerate() {
        pos.extend(std::iter::repeat_n(i, norm(&c.to_string()).chars().count()));
    }
    if pos.len() == a.len() {
        (chars, pos)
    } else {
        (a.to_vec(), (0..a.len()).collect())
    }
}

fn edits(a: &[char], b: &[char]) -> (usize, Vec<[usize; 4]>) {
    // The CTC axis is bounded by two frames per 16px cell.
    let w = b.len() + 1;
    let mut d = vec![0; (a.len() + 1) * w];
    for (j, value) in d[..w].iter_mut().enumerate() {
        *value = j;
    }
    for i in 1..=a.len() {
        d[i * w] = i;
        for j in 1..w {
            let k = i * w + j;
            d[k] =
                (d[k - 1].min(d[k - w]) + 1).min(d[k - w - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
    }
    let (mut i, mut j) = (a.len(), b.len());
    let mut changes = vec![];
    let mut last = 0;
    while i > 0 || j > 0 {
        let k = i * w + j;
        let (ni, nj, kind) = if i > 0 && j > 0 && a[i - 1] == b[j - 1] {
            (i - 1, j - 1, 0)
        } else if i > 0 && j > 0 && d[k] == d[k - w - 1] + 1 {
            (i - 1, j - 1, 1)
        } else if j > 0 && d[k] == d[k - 1] + 1 {
            (i, j - 1, 2)
        } else {
            (i - 1, j, 3)
        };
        if kind != 0 {
            if kind == last {
                let v: &mut [usize; 4] = changes.last_mut().unwrap();
                v[0] = ni;
                v[2] = nj;
            } else {
                changes.push([ni, i, nj, j]);
            }
        }
        (i, j, last) = (ni, nj, kind);
    }
    changes.reverse();
    (*d.last().unwrap(), changes)
}

pub(super) fn review(raw: &str, ct: Option<&Reading>, stop: &str) -> Review {
    let Some(ct) = ct else {
        return Review {
            text: raw.into(),
            marked: raw.into(),
            spans: vec![],
            agreement: None,
            fallback: None,
        };
    };
    let left = if matches!(raw.trim(), "（沒有文字）" | "(沒有文字)") {
        ""
    } else {
        raw
    };
    let a: Vec<_> = norm(left).chars().collect();
    let b: Vec<_> = norm(&ct.text).chars().collect();
    let (dist, changes) = edits(&a, &b);
    let agreement = Some(1. - dist as f64 / a.len().max(b.len()).max(1) as f64);
    if stop != "eos" && !ct.text.is_empty() {
        let hint: String = a.iter().take(40).collect();
        return Review {
            text: ct.text.clone(),
            marked: format!("⟦{hint}|{}⟧", ct.text),
            agreement,
            fallback: Some("ctc"),
            spans: vec![Span {
                start: 0,
                end: ct.text.chars().count(),
                llm: hint,
                ctc: ct.text.clone(),
                low: false,
                pick: Some("ctc"),
            }],
        };
    }
    let (llm, pos) = positions(left, &a);
    let (ctc, other) = positions(&ct.text, &b);
    let mut text = Vec::<char>::new();
    let mut marked = String::new();
    let mut spans = vec![];
    let mut previous = 0;
    for [i, k, j, l] in changes {
        let from = pos.get(i).copied().unwrap_or(llm.len()).max(previous);
        let end = if k > i {
            (pos[k - 1] + 1).max(from)
        } else {
            from
        };
        text.extend(&llm[previous..from]);
        marked.extend(&llm[previous..from]);
        let x: String = a[i..k].iter().collect();
        let y: String = b[j..l].iter().collect();
        let start = text.len();
        let latin = x.is_ascii() && y.is_ascii() && !y.is_empty();
        if latin {
            text.extend(&ctc[other[j]..=other[l - 1]]);
        } else {
            text.extend(&llm[from..end]);
        }
        marked.push_str(&format!("⟦{x}|{y}⟧"));
        spans.push(Span {
            start,
            end: text.len(),
            llm: x,
            ctc: y,
            low: ct
                .conf
                .get(j..l)
                .is_some_and(|a| a.iter().any(|&c| c < 0.5)),
            pick: latin.then_some("ctc"),
        });
        previous = end;
    }
    text.extend(&llm[previous..]);
    marked.extend(&llm[previous..]);
    Review {
        text: text.into_iter().collect(),
        marked,
        spans,
        agreement,
        fallback: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn read(text: &str) -> Reading {
        Reading {
            text: text.into(),
            conf: vec![0.4; text.chars().count()],
            frames: 0,
            ids: vec![],
            logp: vec![],
        }
    }
    #[test]
    fn agreement_and_indices() {
        let r = review(" 王 A１乙 ", Some(&read("王A2甲")), "eos");
        assert_eq!(r.text, "王 A１乙");
        assert_eq!(r.marked, "王 A⟦1乙|2甲⟧");
        assert!(r.spans[0].low);
        let r = review("臺灣 SiriDear", Some(&read("臺灣SikaDeer")), "eos");
        assert_eq!(r.text, "臺灣 SikaDeer");
        assert_eq!(r.spans[0].start, 5);
        assert_eq!(r.marked, "臺灣 Si⟦ri|ka⟧De⟦a|e⟧r");
        assert_eq!(review("甲", Some(&read("乙")), "cap").fallback, Some("ctc"));
    }
    #[test]
    fn guard() {
        let mut v = [2, 3, 4].repeat(7);
        assert!(!trim_loop(&mut v));
        v.extend([2, 3, 4]);
        assert!(trim_loop(&mut v));
        assert_eq!(v, [2, 3, 4]);
    }
}
