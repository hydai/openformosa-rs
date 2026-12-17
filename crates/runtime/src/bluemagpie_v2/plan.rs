//! Integer allocation on the 100 Hz timeline, after the timing network.
//! Input indices refer to phones. Pause slot zero precedes the first phone.
use super::acoustic::MAX_FRAMES;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

const MAX_TICKS: usize = MAX_FRAMES * 2;
#[derive(Deserialize, Clone)]
pub struct Span {
    pub idx: Vec<usize>,
    pub rate: f64,
    pub emph: u8,
    pub ticks: Option<usize>,
}
#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Fit {
    Fill,
    Max,
}

#[derive(Deserialize)]
pub struct Request {
    pub natural: Vec<usize>,
    pub pause: Vec<usize>,
    pub elasticity: Vec<f64>,
    pub punct: Vec<bool>,
    pub spans: Vec<Span>,
    pub pauses: Vec<(usize, usize)>,
    pub total: Option<usize>,
    pub fit: Fit,
    pub edge: usize,
    pub tail: Option<usize>,
}

#[derive(Serialize, Debug)]
pub struct Plan {
    pub d: Vec<usize>,
    pub p: Vec<usize>,
    pub stress: Vec<u8>,
    pub failed_spans: Vec<usize>,
    pub failed_total: bool,
    pub ticks: usize,
    pub natural_ticks: usize,
}

#[derive(Clone, Copy)]
struct Cell {
    length: f64,
    elasticity: f64,
    low: f64,
    high: f64,
}

impl Cell {
    fn at(&self, lambda: f64) -> f64 {
        (self.length.max(0.001) * (lambda * self.elasticity).exp()).clamp(self.low, self.high)
    }
}

// Solve for a common multiplier and distribute the remaining ticks inside
// the integer bounds. Equal fractions keep the original phone order.
fn allocate(cells: &[Cell], target: i64) -> (Vec<usize>, bool) {
    let low = cells.iter().map(|c| c.low).sum::<f64>();
    let high = cells.iter().map(|c| c.high).sum::<f64>();
    let feasible = (low..=high).contains(&(target as f64));
    let mut a = -20.;
    let mut b = 20.;
    if feasible {
        for _ in 0..80 {
            let m = (a + b) / 2.;
            if cells.iter().map(|c| c.at(m)).sum::<f64>() < target as f64 {
                a = m
            } else {
                b = m
            }
        }
    }
    let mut fractions = Vec::with_capacity(cells.len());
    let mut values = Vec::with_capacity(cells.len());
    for c in cells {
        let d = if feasible {
            c.at((a + b) / 2.)
        } else if (target as f64) < low {
            c.low
        } else {
            c.high
        };
        fractions.push(d.fract());
        values.push(d.floor().max(c.low.ceil()).min(c.high.floor()) as usize);
    }
    let mut need = target - values.iter().sum::<usize>() as i64;
    if feasible && need != 0 {
        let mut order: Vec<_> = (0..cells.len()).collect();
        order.sort_by(|&i, &j| {
            if need > 0 {
                fractions[j].total_cmp(&fractions[i])
            } else {
                fractions[i].total_cmp(&fractions[j])
            }
        });
        for i in order.into_iter().cycle().take(10 * cells.len()) {
            if need == 0 {
                break;
            }
            let step = need.signum();
            let next = values[i] as i64 + step;
            if (cells[i].low..=cells[i].high).contains(&(next as f64)) {
                values[i] = next as usize;
                need -= step;
            }
        }
    }
    (values, feasible && need == 0)
}

struct Timeline<'a> {
    input: &'a Request,
    d: Vec<f64>,
    p: Vec<f64>,
    fixed_d: Vec<bool>,
    fixed_p: Vec<bool>,
}

impl Timeline<'_> {
    fn fit(
        &mut self,
        phones: std::ops::Range<usize>,
        slots: std::ops::Range<usize>,
        target: usize,
    ) -> bool {
        let fixed = phones
            .clone()
            .filter(|&i| self.fixed_d[i])
            .map(|i| self.d[i])
            .sum::<f64>()
            + slots
                .clone()
                .filter(|&i| self.fixed_p[i])
                .map(|i| self.p[i])
                .sum::<f64>();
        let rest = target as f64 - fixed;
        let di: Vec<_> = phones.filter(|&i| !self.fixed_d[i]).collect();
        let pi: Vec<_> = slots.filter(|&i| !self.fixed_p[i]).collect();
        let natural =
            di.iter().map(|&i| self.d[i]).sum::<f64>() + pi.iter().map(|&i| self.p[i]).sum::<f64>();
        if natural > 0. && rest / natural > 1.25 {
            for &i in &pi {
                if i > 0 && self.p[i] == 0. && self.input.punct[i - 1] {
                    self.p[i] = 12.;
                }
            }
        }
        let mut ok = false;
        // A silence of one or two ticks is closed. Refit the other cells.
        for pass in 0..4 {
            let active: Vec<_> = pi.iter().copied().filter(|&i| self.p[i] > 0.).collect();
            let mut cells = Vec::with_capacity(di.len() + active.len());
            for &i in &di {
                let x = self.d[i];
                cells.push(Cell {
                    length: x,
                    elasticity: self.input.elasticity[i],
                    low: 2f64.max(0.35 * x),
                    high: (4. * x).max(x + 4.),
                });
            }
            for &i in &active {
                let x = self.p[i];
                cells.push(Cell {
                    length: x,
                    elasticity: 2.,
                    low: 0.,
                    high: (6. * x).max(150.),
                });
            }
            let (values, feasible) = allocate(&cells, rest.round_ties_even() as i64);
            let mut tiny = false;
            for (&i, &t) in active.iter().zip(&values[di.len()..]) {
                if t == 1 || t == 2 {
                    self.p[i] = 0.;
                    tiny = true;
                }
            }
            if tiny && pass < 3 {
                continue;
            }
            for (&i, &t) in di.iter().zip(&values) {
                self.d[i] = t as f64;
                self.fixed_d[i] = true;
            }
            for (&i, &t) in active.iter().zip(&values[di.len()..]) {
                self.p[i] = if t < 3 { 0. } else { t as f64 };
            }
            for &i in &pi {
                self.fixed_p[i] = true;
            }
            ok = feasible && !tiny;
            break;
        }
        ok
    }
}

pub fn plan(input: &Request) -> Result<Plan> {
    let n = input.natural.len();
    ensure!(
        (1..=MAX_TICKS).contains(&n)
            && input.pause.len() == n + 1
            && input.elasticity.len() == n
            && input.punct.len() == n,
        "invalid phone timeline"
    );
    ensure!(
        input
            .natural
            .iter()
            .chain(&input.pause)
            .chain(&input.tail)
            .chain(&input.total)
            .all(|&x| x <= MAX_TICKS)
            && input
                .elasticity
                .iter()
                .all(|&x| x.is_finite() && x > 0. && x <= 4.)
            && input.edge <= MAX_TICKS,
        "invalid timing inputs"
    );
    let mut t = Timeline {
        input,
        d: input.natural.iter().map(|&x| x as f64).collect(),
        p: input.pause.iter().map(|&x| x as f64).collect(),
        fixed_d: vec![false; n],
        fixed_p: vec![false; n + 1],
    };
    let mut stress = vec![0; n];
    let mut exact = Vec::new();
    for (id, s) in input.spans.iter().enumerate() {
        ensure!(
            !s.idx.is_empty()
                && s.idx.iter().all(|&i| i < n)
                && s.idx.windows(2).all(|w| w[0] + 1 == w[1])
                && s.emph <= 2
                && s.rate > 0.
                && s.rate.is_finite()
                && s.ticks.is_none_or(|v| v <= MAX_TICKS),
            "invalid timing span"
        );
        for (j, &i) in s.idx.iter().enumerate() {
            stress[i] = stress[i].max(s.emph);
            t.d[i] *= [1., 1.25, 1.5][s.emph as usize] * s.rate;
            if j + 1 < s.idx.len() {
                t.p[i + 1] *= s.rate;
            }
            ensure!(
                t.d[i] <= MAX_TICKS as f64 && t.p[i + 1] <= MAX_TICKS as f64,
                "span exceeds capacity"
            );
        }
        if let Some(ticks) = s.ticks {
            exact.push((id, s.idx[0], s.idx.len(), ticks));
        }
    }
    for &(i, ticks) in &input.pauses {
        ensure!(i <= n && ticks <= MAX_TICKS, "invalid pause");
        t.p[i] = ticks as f64;
        t.fixed_p[i] = true;
    }
    if input.total.is_none() && !t.fixed_p[n] {
        t.p[n] = t.p[n].max(input.tail.unwrap_or(0) as f64);
    }
    let mut failed_spans = Vec::new();
    exact.sort_by_key(|x| x.2);
    for (id, i, len, ticks) in exact {
        if !t.fit(i..i + len, i + 1..i + len, ticks) {
            failed_spans.push(id);
        }
    }
    let mut failed_total = false;
    if let Some(total) = input.total {
        for i in [0, n] {
            if !t.fixed_p[i] {
                t.p[i] = t.p[i].min(input.edge as f64);
                t.fixed_p[i] = true;
            }
        }
        if input.fit == Fit::Fill || t.d.iter().chain(&t.p).sum::<f64>() > total as f64 {
            failed_total = !t.fit(0..n, 0..n + 1, total);
        }
    }
    let d: Vec<_> =
        t.d.iter()
            .map(|x| x.round_ties_even().max(1.) as usize)
            .collect();
    let p: Vec<_> = t.p.iter().map(|x| x.round_ties_even() as usize).collect();
    let ticks = d.iter().chain(&p).sum();
    ensure!(ticks <= MAX_TICKS, "planned timing exceeds capacity");
    Ok(Plan {
        d,
        p,
        stress,
        failed_spans,
        failed_total,
        ticks,
        natural_ticks: input.natural.iter().chain(&input.pause).sum(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn req() -> Request {
        Request {
            natural: vec![9, 9, 9, 9],
            pause: vec![30, 0, 0, 0, 30],
            elasticity: vec![0.8, 1., 1., 0.8],
            spans: vec![],
            pauses: vec![],
            punct: vec![false, true, false, false],
            edge: 3,
            total: None,
            tail: Some(30),
            fit: Fit::Fill,
        }
    }
    #[test]
    fn time_budget_respects_fixed_spans_and_pauses() -> Result<()> {
        let mut r = req();
        r.total = Some(100);
        r.pauses.push((2, 20));
        r.spans.push(Span {
            idx: vec![2, 3],
            emph: 2,
            rate: 1.,
            ticks: Some(30),
        });
        let p = plan(&r)?;
        assert!(!p.failed_total && p.failed_spans.is_empty());
        assert_eq!(p.p, [3, 0, 20, 0, 3]);
        assert_eq!(p.stress, [0, 0, 2, 2]);
        assert_eq!(p.d[2] + p.d[3], 30);
        assert_eq!(p.ticks, 100);
        Ok(())
    }
    #[test]
    fn punctuation_and_infeasible_budget() -> Result<()> {
        let mut r = req();
        r.total = Some(100);
        let p = plan(&r)?;
        assert_eq!(p.ticks, 100);
        assert!(p.p[2] >= 3);
        r.total = Some(2);
        assert!(plan(&r)?.failed_total);
        r.total = Some(180);
        r.fit = Fit::Max;
        assert_eq!(plan(&r)?.ticks, 42);
        Ok(())
    }
    #[test]
    fn invalid_and_oversized_timing() {
        let mut r = req();
        r.pauses.push((5, 0));
        assert!(plan(&r).is_err());
        r.pauses.clear();
        r.natural[0] = MAX_TICKS;
        assert!(plan(&r).is_err());
        r.natural[0] = 9;
        r.elasticity[0] = f64::NAN;
        assert!(plan(&r).is_err());
    }
    #[test]
    fn ties_to_even_and_explicit_tail() -> Result<()> {
        let mut r = req();
        r.spans.push(Span {
            idx: vec![0, 1],
            emph: 2,
            rate: 1.,
            ticks: None,
        });
        r.natural[0] = 7;
        r.pauses.push((4, 0));
        let p = plan(&r)?;
        assert_eq!(p.d, [10, 14, 9, 9]);
        assert_eq!(p.p[4], 0);
        Ok(())
    }
}
