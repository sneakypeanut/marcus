pub mod a2ui;
pub mod audio;
pub mod avatar_telemetry;
pub mod call;
pub mod coder;
pub mod config;
pub mod daemon;
pub mod gateway;
pub mod protocol;
pub mod shim;
pub mod sip;
pub mod speaker;
pub mod speech;
pub mod state;
pub mod supervisor;
pub mod viewer;
pub mod vision;
pub mod wake;
pub mod workers;

/// Shared speech sanitizer for both live TTS (`speech::server`) and background
/// worker announcements (`workers`). Strips code fences, markdown table rows,
/// headings/bullets/links, emojis/pictographs, and formatting markers.
pub fn sanitize_for_speech(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_code_fence = false;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence {
            continue;
        }
        // Skip markdown table rows (`| Col | Col |`) and separator rows (`|---|---|`).
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            continue;
        }
        let no_emoji: String = trimmed
            .chars()
            .filter(|&c| {
                let cp = c as u32;
                !matches!(
                    cp,
                    0x200D | 0xFE0E..=0xFE0F | 0x2600..=0x27BF | 0x1F000..=0x1FAFF
                )
            })
            .collect();
        let without_links = strip_markdown_links(&no_emoji);
        let stripped_prefix = without_links
            .trim_start_matches('#')
            .trim()
            .strip_prefix("- ")
            .or_else(|| without_links.trim_start_matches('#').trim().strip_prefix("* "))
            .unwrap_or_else(|| without_links.trim_start_matches('#').trim());
        let cleaned = stripped_prefix
            .replace('`', "")
            .replace("**", "")
            .replace("__", "");
        // ZeroClaw appends "*Turn stopped: reached maximum tool iterations (3).*"
        // when a turn hits its tool cap; that is a log line, not speech.
        if cleaned.trim_matches(|c: char| c == '*' || c == '_' || c.is_whitespace()).starts_with("Turn stopped:") {
            continue;
        }
        let collapsed = cleaned
            .split_whitespace()
            .filter(|tok| {
                let t = tok.trim_matches(|c: char| matches!(c, '(' | ')' | '<' | '>' | '[' | ']' | ',' | '.'));
                !(t.starts_with("https://") || t.starts_with("http://") || looks_like_id(t))
            })
            .collect::<Vec<_>>()
            .join(" ");
        if collapsed.chars().any(|c| c.is_alphanumeric()) {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&collapsed);
        }
    }
    out
}

/// UUIDs and hashes such as `f7ca6294-…` or `a3fc4bb`, which are noise when spoken.
/// Both a hex letter and a digit are required, so dates and phone numbers stay.
fn looks_like_id(token: &str) -> bool {
    token.chars().count() >= 7
        && token.chars().all(|c| c.is_ascii_hexdigit() || c == '-' || c == '…')
        && token.chars().any(|c| c.is_ascii_digit())
        && token.chars().any(|c| matches!(c.to_ascii_lowercase(), 'a'..='f'))
}

fn strip_markdown_links(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(open_br) = rest.find('[') {
        out.push_str(&rest[..open_br]);
        let after_br = &rest[open_br + 1..];
        if let Some(close_br) = after_br.find("](") {
            let label = &after_br[..close_br];
            let after_paren = &after_br[close_br + 2..];
            if let Some(close_paren) = after_paren.find(')') {
                out.push_str(label);
                rest = &after_paren[close_paren + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_br;
    }
    out.push_str(rest);
    out
}
