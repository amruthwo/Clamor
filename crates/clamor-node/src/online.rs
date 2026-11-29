//! Online mode: the model may search the web while it answers (a person's choice, off by
//! default). Searches go to DuckDuckGo from the coordinator, without an account; the results
//! (title, address, snippet) go to the model as a tool result, and the answer lists its sources.
//!
//! Not in private chats (their words never leave the asker's device).
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

/// Searches one reply may make.
pub const MAX_SEARCHES: usize = 3;
/// Results given to the model per search.
const MAX_RESULTS: usize = 6;

/// A web page the answer drew on.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub title: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub snippet: String,
}

/// The tool the model is offered (OpenAI's shape; the model's template describes it).
pub fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web. Use it for current events, facts you are unsure of, or anything that may have changed recently. Returns the top results: title, address and a short excerpt.",
            "parameters": {
                "type": "object",
                "properties": { "query": { "type": "string", "description": "What to search for, as you would type it into a search engine." } },
                "required": ["query"]
            }
        }
    }])
}

/// A note for the model about its new ability (and how to cite).
pub const SYSTEM_NOTE: &str = "You can search the web with the web_search tool. Your own knowledge stops at your training date: for anything recent or changing (news, latest versions, prices, weather, schedules, who holds a role now) or facts you are not sure of, call web_search first instead of guessing. For timeless questions, answer directly. After searching, answer from the results and cite the ones you used by their number, like [1]; never cite a number you were not given.";

/// The note with today's date: models assume it is still their training year (Qwen3 searched for
/// "newest stable Rust version 2023").
pub fn system_note() -> String {
    let days = (clamor_proto::unix_now() / 86_400) as i64;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("Today is {y}-{m:02}-{d:02} (UTC). {SYSTEM_NOTE}")
}

/// Search DuckDuckGo. Test hook: CLAMOR_TEST_SEARCH_RESULTS (a JSON list of sources) answers
/// without the network.
pub fn search(query: &str) -> Result<Vec<Source>, String> {
    if let Ok(canned) = std::env::var("CLAMOR_TEST_SEARCH_RESULTS") {
        return serde_json::from_str(&canned).map_err(|e| e.to_string());
    }
    let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(15))).build().new_agent();
    let mut resp = agent
        .post("https://html.duckduckgo.com/html/")
        // A plain browser-like name, nothing about this swarm or person.
        .header("User-Agent", "Mozilla/5.0 (compatible; Clamor)")
        .send_form([("q", query)])
        .map_err(|e| format!("DuckDuckGo could not be reached: {e}"))?;
    let html = resp.body_mut().read_to_string().map_err(|e| e.to_string())?;
    let hits = parse_results(&html);
    if hits.is_empty() && html.contains("anomaly") {
        return Err("DuckDuckGo is asking to slow down; try again in a little while".into());
    }
    Ok(hits)
}

/// The results in a DuckDuckGo HTML page: each `result__a` link (its address and title) and the
/// `result__snippet` after it. Ads (y.js links) are skipped.
pub fn parse_results(html: &str) -> Vec<Source> {
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(i) = rest.find("class=\"result__a\"") {
        rest = &rest[i..];
        let tag_end = rest.find('>').unwrap_or(rest.len());
        let tag = &rest[..tag_end];
        let href = attr(tag, "href").unwrap_or_default();
        let after = &rest[tag_end.min(rest.len())..];
        let title = after.get(1..).and_then(|a| a.find("</a>").map(|j| &a[..j])).map(text_of).unwrap_or_default();
        // The snippet belongs to this result if it comes before the next one.
        let next = after.find("class=\"result__a\"").unwrap_or(after.len());
        let snippet = after[..next].find("class=\"result__snippet\"").map(|s| {
            let s = &after[s..];
            let start = s.find('>').map(|k| k + 1).unwrap_or(0);
            let end = s[start..].find("</a>").or_else(|| s[start..].find("</td>")).map(|e| start + e).unwrap_or(s.len());
            text_of(&s[start..end])
        });
        if let Some(url) = real_url(&href) {
            if !title.is_empty() && !out.iter().any(|s: &Source| s.url == url) {
                out.push(Source { title, url, snippet: snippet.unwrap_or_default() });
            }
        }
        rest = &rest[1..];
        if out.len() >= MAX_RESULTS {
            break;
        }
    }
    out
}

fn attr(tag: &str, name: &str) -> Option<String> {
    let key = format!("{name}=\"");
    let i = tag.find(&key)? + key.len();
    let j = tag[i..].find('"')? + i;
    Some(unescape(&tag[i..j]))
}

/// The page a result points at: direct links, or DuckDuckGo's redirect (`/l/?uddg=<address>`).
fn real_url(href: &str) -> Option<String> {
    let href = if href.starts_with("//") { format!("https:{href}") } else { href.to_string() };
    if href.contains("duckduckgo.com/y.js") {
        return None; // an ad
    }
    if let Some(i) = href.find("uddg=") {
        let enc = &href[i + 5..];
        let enc = enc.split('&').next().unwrap_or(enc);
        return Some(percent_decode(enc)).filter(|u| u.starts_with("http"));
    }
    Some(href).filter(|u| u.starts_with("http"))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Visible text of an HTML fragment: tags dropped, entities decoded, spaces tidied.
fn text_of(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    unescape(&out).split_whitespace().collect::<Vec<_>>().join(" ")
}

fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(end) = rest.find(';').filter(|e| *e <= 10) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let ent = &rest[1..end];
        let ch = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16).ok().and_then(char::from_u32),
            e if e.starts_with('#') => e[1..].parse().ok().and_then(char::from_u32),
            _ => None,
        };
        match ch {
            Some(c) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The tool result the model reads: numbered results (numbers continue across searches, so
/// [n] always means the same source).
pub fn results_text(query: &str, hits: &[Source], first_number: usize) -> String {
    if hits.is_empty() {
        return format!("No results for \"{query}\".");
    }
    hits.iter()
        .enumerate()
        .map(|(i, h)| format!("[{}] {}\n{}\n{}", first_number + i, h.title, h.url, h.snippet))
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: &str = r#"<div class="result"><h2><a rel="nofollow" class="result__a" href="https://www.rust-lang.org/">Rust Programming <b>Language</b></a></h2>
        <a class="result__snippet" href="https://www.rust-lang.org/">A language empowering everyone to build <b>reliable</b> &amp; efficient software.</a></div>
        <div class="result result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x">An ad</a></div>
        <div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FRust_(programming_language)&amp;rut=abc">Rust (programming language) - Wikipedia</a>
        <a class="result__snippet">Rust is a general&#x2d;purpose language. It&#39;s fast.</a></div>"#;

    #[test]
    fn duckduckgo_results_are_read() {
        let hits = parse_results(PAGE);
        assert_eq!(hits.len(), 2, "the ad is skipped: {hits:?}");
        assert_eq!(hits[0], Source { title: "Rust Programming Language".into(), url: "https://www.rust-lang.org/".into(), snippet: "A language empowering everyone to build reliable & efficient software.".into() });
        assert_eq!(hits[1].url, "https://en.wikipedia.org/wiki/Rust_(programming_language)", "redirect links are unwrapped");
        assert_eq!(hits[1].snippet, "Rust is a general-purpose language. It's fast.");
        assert!(parse_results("<html>nothing here</html>").is_empty());
    }

    /// A real results page saved from DuckDuckGo (CLAMOR_DDG_PAGE=<file>; skipped without).
    #[test]
    fn a_saved_duckduckgo_page() {
        let Ok(path) = std::env::var("CLAMOR_DDG_PAGE") else { return };
        let hits = parse_results(&std::fs::read_to_string(path).unwrap());
        for h in &hits {
            eprintln!("{} | {} | {}", h.title, h.url, h.snippet.chars().take(60).collect::<String>());
        }
        assert!(hits.len() >= 3 && hits.iter().all(|h| h.url.starts_with("http") && !h.title.is_empty()), "{hits:?}");
    }

    #[test]
    fn the_note_has_todays_date() {
        let n = system_note();
        let year: i64 = n[9..13].parse().unwrap();
        assert!(n.starts_with("Today is ") && year >= 2026 && n.contains("web_search"), "{n}");
    }

    #[test]
    fn results_are_numbered_across_searches() {
        let hits = parse_results(PAGE);
        let t = results_text("rust", &hits, 3);
        assert!(t.starts_with("[3] Rust Programming Language\nhttps://www.rust-lang.org/"), "{t}");
        assert!(t.contains("[4] Rust (programming language)"), "{t}");
        assert_eq!(results_text("zzz", &[], 1), "No results for \"zzz\".");
    }
}
