//! Pronounce only verbalizations from the 12-digit V2 integer lattice.
use anyhow::{Result, bail, ensure};

// Three groups of four digits, up to three small units per group,
// plus 萬 and 億. A joining 零 replaces at least one omitted digit.
const MAX_CHARS: usize = 3 * (4 + 3) + 2;
pub const MAX_INTEGER_BYTES: usize = MAX_CHARS * 3;
pub const MAX_PINYIN_BYTES: usize = MAX_CHARS * "liǎng".len();

/// Write lower-case, tone-marked UTF-8 without a trailing NUL. Leave the
/// destination untouched on invalid input or insufficient capacity.
pub fn integer_pinyin(word: &str, dst: &mut [u8]) -> Result<usize> {
    ensure!(
        !word.is_empty() && word.len() <= MAX_INTEGER_BYTES,
        "integer length"
    );
    let mut bytes = [0; MAX_PINYIN_BYTES];
    let mut used = 0;
    for c in word.chars() {
        // In this 16-character alphabet only 二 begins with a vowel.
        // Every syllable ends in a lower-case pinyin letter.
        let piece = match c {
            '零' => "líng",
            '一' => "yī",
            '二' if used == 0 => "èr",
            '二' => "'èr",
            '三' => "sān",
            '四' => "sì",
            '五' => "wǔ",
            '六' => "liù",
            '七' => "qī",
            '八' => "bā",
            '九' => "jiǔ",
            '兩' => "liǎng",
            '十' => "shí",
            '百' => "bǎi",
            '千' => "qiān",
            '萬' => "wàn",
            '億' => "yì",
            _ => bail!("invalid integer character"),
        };
        let end = used + piece.len();
        bytes[used..end].copy_from_slice(piece.as_bytes());
        used = end;
    }
    ensure!(used <= dst.len(), "short pinyin buffer");
    dst[..used].copy_from_slice(&bytes[..used]);
    Ok(used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tones_and_boundaries() {
        for (input, expected) in [
            ("二", "èr"),
            ("十二", "shí'èr"),
            ("二零二一", "èrlíng'èryī"),
            ("二二二", "èr'èr'èr"),
            ("兩千兩百二十二", "liǎngqiānliǎngbǎi'èrshí'èr"),
            (
                "零一二三四五六七八九兩十百千萬億",
                "língyī'èrsānsìwǔliùqībājiǔliǎngshíbǎiqiānwànyì",
            ),
        ] {
            let mut dst = [0x7f; MAX_PINYIN_BYTES];
            let n = integer_pinyin(input, &mut dst).unwrap();
            assert_eq!(&dst[..n], expected.as_bytes());
            assert_eq!(dst[n], 0x7f);
        }
    }

    #[test]
    fn bounds_and_no_partial_writes() {
        let mut dst = [42; MAX_PINYIN_BYTES];
        for bad in [
            "",
            "2",
            "２",
            "零點二",
            "二\0",
            "二零二六年",
            "两",
            &"一".repeat(24),
        ] {
            assert!(integer_pinyin(bad, &mut dst).is_err());
        }
        assert!(integer_pinyin("十二", &mut dst[..7]).is_err());
        assert_eq!(dst, [42; MAX_PINYIN_BYTES]);
        let longest = "兩".repeat(MAX_CHARS);
        assert_eq!(integer_pinyin(&longest, &mut dst).unwrap(), dst.len());
        assert_eq!(&dst[..], "liǎng".repeat(MAX_CHARS).as_bytes());
    }
}
