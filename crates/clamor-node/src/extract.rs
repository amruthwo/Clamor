//! Text out of documents people attach to a chat: Word and LibreOffice documents, spreadsheets
//! and slides (zipped XML), EPUB books, web pages, RTF and PDF. Plain text files need none of
//! this (the browser reads them). Only the text goes into the chat, never the file.
//!
//! Runs on whichever Clamor serves the dashboard: in the app that is the person's own device
//! (so a private chat's files never leave it), in a browser the coordinator.
//!
//! Scanned PDFs: pages without text are drawn here as pictures (`Extracted::pages`); the chat
//! then has a model that can see read each one (POST /api/pictures/<id>/read on the
//! coordinator) and puts the pages' text together.
use quick_xml::events::Event;
use quick_xml::Reader;
use std::io::Read;

#[derive(serde::Deserialize)]
pub struct ExtractQuery {
    pub name: String,
}

/// POST /api/extract?name=<file name>, the file's bytes as the body: its text (JSON {text, kind,
/// truncated}), or 400 with why not. Served by whichever Clamor shows the dashboard.
pub async fn handler(axum::extract::Query(q): axum::extract::Query<ExtractQuery>, body: axum::body::Bytes) -> axum::response::Response {
    use axum::response::IntoResponse;
    let name = q.name.clone();
    match tokio::task::spawn_blocking(move || extract(&q.name, &body)).await {
        Ok(Ok(e)) => axum::Json(e).into_response(),
        Ok(Err(why)) => (axum::http::StatusCode::BAD_REQUEST, why).into_response(),
        Err(_) => (axum::http::StatusCode::INTERNAL_SERVER_ERROR, format!("{name}: reading it failed")).into_response(),
    }
}

/// Largest file accepted.
pub const MAX_FILE: usize = 20 << 20;
/// Most text kept (as for plain text files).
pub const MAX_TEXT: usize = 512 << 10;
/// Spreadsheet rows read per sheet: enough to understand a sheet, not a database dump.
const MAX_ROWS: usize = 2000;

/// A document's text, what kind it was, and whether it was cut to MAX_TEXT. A PDF with pages
/// that have no text (scanned) also lists every page in order: its text, or a picture of it to
/// be read; `skipped` scanned pages past MAX_SCANNED were left out.
#[derive(Debug, serde::Serialize)]
pub struct Extracted {
    pub text: String,
    pub kind: &'static str,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pages: Vec<Page>,
    #[serde(skip_serializing_if = "is_zero")]
    pub skipped: u32,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// One page of a PDF with scanned pages: its text, or (none) a JPEG of it, base64.
#[derive(Debug, serde::Serialize)]
pub struct Page {
    pub page: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub picture: Option<String>,
}

/// Most scanned pages drawn for reading: each takes a model a while to read.
pub const MAX_SCANNED: usize = 50;
/// Longest side of a drawn page, in pixels (as pictures attached to a chat).
pub const SCAN_SIDE: u32 = crate::pictures::MAX_SIDE;

/// The file types read here, by extension.
pub fn supported(name: &str) -> Option<&'static str> {
    let ext = name.rsplit('.').next()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "docx" | "docm" => "Word document",
        "odt" => "OpenDocument text",
        "xlsx" | "xlsm" => "Excel spreadsheet",
        "ods" => "OpenDocument spreadsheet",
        "pptx" => "PowerPoint slides",
        "odp" => "OpenDocument slides",
        "epub" => "EPUB book",
        "html" | "htm" | "xhtml" => "web page",
        "rtf" => "RTF document",
        "pdf" => "PDF",
        _ => return None,
    })
}

pub fn extract(name: &str, bytes: &[u8]) -> Result<Extracted, String> {
    let kind = supported(name).ok_or_else(|| format!("{name}: this kind of file is not supported"))?;
    if bytes.len() > MAX_FILE {
        return Err(format!("{name} is too big ({} MB; up to {} MB)", bytes.len() >> 20, MAX_FILE >> 20));
    }
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let text = match ext.as_str() {
        "docx" | "docm" => docx(bytes)?,
        "odt" | "odp" => odf_text(bytes)?,
        "xlsx" | "xlsm" => xlsx(bytes)?,
        "ods" => ods(bytes)?,
        "pptx" => pptx(bytes)?,
        "epub" => epub(bytes)?,
        "html" | "htm" | "xhtml" => html_text(&String::from_utf8_lossy(bytes)),
        "rtf" => rtf(&String::from_utf8_lossy(bytes)),
        "pdf" => match scanned_pdf(bytes)? {
            Some(e) => return Ok(Extracted { kind, ..e }),
            None => pdf(bytes)?,
        },
        _ => unreachable!(),
    };
    let text = tidy(&text);
    if text.trim().is_empty() {
        return Err(if ext == "pdf" {
            format!("{name} has no text to read (a scanned PDF is pictures of pages)")
        } else {
            format!("{name} has no text in it")
        });
    }
    let truncated = text.len() > MAX_TEXT;
    let mut text = text;
    if truncated {
        let mut end = MAX_TEXT;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    Ok(Extracted { text, kind, truncated, pages: Vec::new(), skipped: 0 })
}

/// Blank lines at most two in a row, no trailing spaces.
fn tidy(s: &str) -> String {
    let mut out = String::new();
    let mut blanks = 0;
    for line in s.lines().map(str::trim_end) {
        if line.trim().is_empty() {
            blanks += 1;
            if blanks > 1 {
                continue;
            }
        } else {
            blanks = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim().to_string()
}

// ---------------------------------------------------------------- zipped XML

fn zip_file(bytes: &[u8], path: &str) -> Result<Option<String>, String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| format!("not a valid document: {e}"))?;
    let Ok(mut f) = z.by_name(path) else { return Ok(None) };
    let mut s = String::new();
    // Bounded: a small file can unzip to something huge.
    (&mut f).take(64 << 20).read_to_string(&mut s).map_err(|e| e.to_string())?;
    Ok(Some(s))
}

fn zip_names(bytes: &[u8]) -> Result<Vec<String>, String> {
    let z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| format!("not a valid document: {e}"))?;
    Ok(z.file_names().filter_map(|n| n.ok()).map(|n| n.to_string()).collect())
}

/// One step through an XML document: an element opens (local name, attributes) or closes, or
/// there is text (entities resolved).
enum Step {
    Open(String, Vec<(String, String)>, #[allow(dead_code)] bool),
    Close(String),
    Text(String),
}

fn walk(xml: &str, mut on: impl FnMut(Step)) {
    let mut r = Reader::from_str(xml);
    r.config_mut().trim_text(false);
    let attrs = |e: &quick_xml::events::BytesStart| -> Vec<(String, String)> {
        e.attributes()
            .flatten()
            .map(|a| (a.key.local_name().as_ref().to_string(), quick_xml::escape::unescape(&a.value).map(|c| c.into_owned()).unwrap_or_default()))
            .collect()
    };
    let local = |n: quick_xml::name::LocalName| n.as_ref().to_string();
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) => on(Step::Open(local(e.local_name()), attrs(&e), false)),
            Ok(Event::Empty(e)) => {
                let n = local(e.local_name());
                on(Step::Open(n.clone(), attrs(&e), true));
                on(Step::Close(n));
            }
            Ok(Event::End(e)) => on(Step::Close(local(e.local_name()))),
            Ok(Event::Text(t)) => on(Step::Text(t.xml10_content().into_owned())),
            Ok(Event::CData(t)) => on(Step::Text(t.to_string())),
            Ok(Event::GeneralRef(g)) => {
                let s = match g.resolve_char_ref() {
                    Ok(Some(c)) => c.to_string(),
                    _ => match &*g {
                        "amp" => "&".into(),
                        "lt" => "<".into(),
                        "gt" => ">".into(),
                        "quot" => "\"".into(),
                        "apos" => "'".into(),
                        "nbsp" => " ".into(),
                        _ => String::new(),
                    },
                };
                on(Step::Text(s));
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
}

fn attr<'a>(a: &'a [(String, String)], name: &str) -> Option<&'a str> {
    a.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// Word: paragraphs (w:p), text runs (w:t), tabs and breaks, tables as " | "-separated rows.
fn docx(bytes: &[u8]) -> Result<String, String> {
    let xml = zip_file(bytes, "word/document.xml")?.ok_or("no document text in it (word/document.xml)")?;
    let mut out = String::new();
    let mut in_t = false;
    let mut cell_texts: Vec<String> = Vec::new();
    let mut in_cell = 0;
    walk(&xml, |s| match s {
        Step::Open(n, _, _) => match n.as_str() {
            "t" => in_t = true,
            "tab" => out.push('\t'),
            "br" | "cr" => out.push('\n'),
            "tc" => {
                in_cell += 1;
                cell_texts.push(String::new());
            }
            _ => {}
        },
        Step::Close(n) => match n.as_str() {
            "t" => in_t = false,
            "p" if in_cell == 0 => out.push('\n'),
            "p" => {
                if let Some(c) = cell_texts.last_mut() {
                    c.push(' ');
                }
            }
            "tc" => in_cell -= 1,
            "tr" => {
                let row: Vec<String> = cell_texts.drain(..).map(|c| c.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
                out.push_str(&row.join(" | "));
                out.push('\n');
            }
            "tbl" => out.push('\n'),
            _ => {}
        },
        Step::Text(t) if in_t => match cell_texts.last_mut().filter(|_| in_cell > 0) {
            Some(c) => c.push_str(&t),
            None => out.push_str(&t),
        },
        _ => {}
    });
    Ok(out)
}

/// OpenDocument text and slides: paragraphs and headings (text:p, text:h), spaces and tabs,
/// slides (draw:page) numbered.
fn odf_text(bytes: &[u8]) -> Result<String, String> {
    let xml = zip_file(bytes, "content.xml")?.ok_or("no content in it (content.xml)")?;
    let mut out = String::new();
    let mut depth = 0;
    let mut page = 0;
    // Inside a table row: its cells' text.
    let mut cells: Option<Vec<String>> = None;
    walk(&xml, |s| match s {
        Step::Open(n, a, _) => match n.as_str() {
            "table-row" => cells = Some(Vec::new()),
            "table-cell" => {
                if let Some(c) = cells.as_mut() {
                    c.push(String::new());
                }
            }
            "p" | "h" => depth += 1,
            "s" => out.push_str(&" ".repeat(attr(&a, "c").and_then(|c| c.parse().ok()).unwrap_or(1).min(80))),
            "tab" => out.push('\t'),
            "line-break" => out.push('\n'),
            "page" => {
                page += 1;
                out.push_str(&format!("\n## Slide {page}\n"));
            }
            _ => {}
        },
        Step::Close(n) => match n.as_str() {
            "p" | "h" => {
                depth -= 1;
                match cells.as_mut().and_then(|c| c.last_mut()) {
                    Some(cell) => cell.push(' '),
                    None => out.push('\n'),
                }
            }
            "table-row" => {
                if let Some(c) = cells.take() {
                    out.push_str(&c.iter().map(|x| x.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join(" | "));
                    out.push('\n');
                }
            }
            _ => {}
        },
        Step::Text(t) if depth > 0 => match cells.as_mut().and_then(|c| c.last_mut()) {
            Some(cell) => cell.push_str(&t),
            None => out.push_str(&t),
        },
        _ => {}
    });
    Ok(out)
}

/// Excel: each sheet's rows as comma-separated values (shared strings resolved).
fn xlsx(bytes: &[u8]) -> Result<String, String> {
    let mut shared: Vec<String> = Vec::new();
    if let Some(xml) = zip_file(bytes, "xl/sharedStrings.xml")? {
        let mut cur: Option<String> = None;
        let mut in_t = false;
        walk(&xml, |s| match s {
            Step::Open(n, _, _) if n == "si" => cur = Some(String::new()),
            Step::Open(n, _, _) if n == "t" => in_t = true,
            Step::Close(n) if n == "t" => in_t = false,
            Step::Close(n) if n == "si" => shared.push(cur.take().unwrap_or_default()),
            Step::Text(t) if in_t => {
                if let Some(c) = cur.as_mut() {
                    c.push_str(&t);
                }
            }
            _ => {}
        });
    }
    // Sheet names in workbook order (sheet1.xml, sheet2.xml, ... follow it).
    let mut names: Vec<String> = Vec::new();
    if let Some(xml) = zip_file(bytes, "xl/workbook.xml")? {
        walk(&xml, |s| {
            if let Step::Open(n, a, _) = s {
                if n == "sheet" {
                    names.push(attr(&a, "name").unwrap_or("").to_string());
                }
            }
        });
    }
    let mut sheets: Vec<(u32, String)> = zip_names(bytes)?
        .into_iter()
        .filter_map(|p| p.strip_prefix("xl/worksheets/sheet").and_then(|r| r.strip_suffix(".xml")).and_then(|n| n.parse().ok()).map(|n| (n, p.clone())))
        .collect();
    sheets.sort();
    let mut out = String::new();
    for (i, (n, path)) in sheets.iter().enumerate() {
        let Some(xml) = zip_file(bytes, path)? else { continue };
        let title = names.get(i).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| format!("Sheet {n}"));
        out.push_str(&format!("## {title}\n"));
        let (mut row, mut cell, mut kind, mut in_v, mut rows) = (Vec::<String>::new(), String::new(), String::new(), false, 0usize);
        walk(&xml, |s| match s {
            Step::Open(n, a, _) if n == "c" => {
                kind = attr(&a, "t").unwrap_or("").to_string();
                cell.clear();
            }
            Step::Open(n, _, _) if n == "v" || n == "t" => in_v = true,
            Step::Close(n) if n == "v" || n == "t" => in_v = false,
            Step::Close(n) if n == "c" => {
                let v = if kind == "s" { cell.trim().parse::<usize>().ok().and_then(|i| shared.get(i).cloned()).unwrap_or_default() } else { cell.clone() };
                row.push(csv_field(&v));
            }
            Step::Close(n) if n == "row" => {
                if rows < MAX_ROWS && row.iter().any(|c| !c.is_empty()) {
                    out.push_str(&row.join(","));
                    out.push('\n');
                    rows += 1;
                }
                row.clear();
            }
            Step::Text(t) if in_v => cell.push_str(&t),
            _ => {}
        });
        out.push('\n');
    }
    Ok(out)
}

fn csv_field(v: &str) -> String {
    let v = v.trim();
    if v.contains([',', '"', '\n']) {
        format!("\"{}\"", v.replace('"', "\"\""))
    } else {
        v.to_string()
    }
}

/// OpenDocument spreadsheets: each table's rows as comma-separated values.
fn ods(bytes: &[u8]) -> Result<String, String> {
    let xml = zip_file(bytes, "content.xml")?.ok_or("no content in it (content.xml)")?;
    let mut out = String::new();
    let (mut row, mut cell, mut in_cell, mut repeat, mut rows) = (Vec::<String>::new(), String::new(), false, 1usize, 0usize);
    walk(&xml, |s| match s {
        Step::Open(n, a, _) if n == "table" => {
            out.push_str(&format!("## {}\n", attr(&a, "name").unwrap_or("Sheet")));
            rows = 0;
        }
        Step::Open(n, a, _) if n == "table-cell" || n == "covered-table-cell" => {
            in_cell = true;
            cell.clear();
            repeat = attr(&a, "number-columns-repeated").and_then(|r| r.parse().ok()).unwrap_or(1).min(50);
        }
        Step::Close(n) if n == "table-cell" || n == "covered-table-cell" => {
            in_cell = false;
            for _ in 0..repeat {
                row.push(csv_field(&cell));
            }
        }
        Step::Close(n) if n == "p" && in_cell => cell.push(' '),
        Step::Close(n) if n == "table-row" => {
            while row.last().is_some_and(|c| c.is_empty()) {
                row.pop();
            }
            if rows < MAX_ROWS && !row.is_empty() {
                out.push_str(&row.join(","));
                out.push('\n');
                rows += 1;
            }
            row.clear();
        }
        Step::Close(n) if n == "table" => out.push('\n'),
        Step::Text(t) if in_cell => cell.push_str(&t),
        _ => {}
    });
    Ok(out)
}

/// PowerPoint: each slide's text (a:t), paragraph by paragraph, slides numbered.
fn pptx(bytes: &[u8]) -> Result<String, String> {
    let mut slides: Vec<(u32, String)> = zip_names(bytes)?
        .into_iter()
        .filter_map(|p| p.strip_prefix("ppt/slides/slide").and_then(|r| r.strip_suffix(".xml")).and_then(|n| n.parse().ok()).map(|n| (n, p.clone())))
        .collect();
    slides.sort();
    let mut out = String::new();
    for (n, path) in slides {
        let Some(xml) = zip_file(bytes, &path)? else { continue };
        out.push_str(&format!("## Slide {n}\n"));
        let mut in_t = false;
        walk(&xml, |s| match s {
            Step::Open(n, _, _) if n == "t" => in_t = true,
            Step::Close(n) if n == "t" => in_t = false,
            Step::Close(n) if n == "p" => out.push('\n'),
            Step::Open(n, _, _) if n == "br" => out.push('\n'),
            Step::Text(t) if in_t => out.push_str(&t),
            _ => {}
        });
        out.push('\n');
    }
    Ok(out)
}

/// EPUB: the book's chapters in reading order (the package's spine), as text.
fn epub(bytes: &[u8]) -> Result<String, String> {
    let container = zip_file(bytes, "META-INF/container.xml")?.ok_or("not an EPUB (no META-INF/container.xml)")?;
    let mut opf_path = String::new();
    walk(&container, |s| {
        if let Step::Open(n, a, _) = s {
            if n == "rootfile" && opf_path.is_empty() {
                opf_path = attr(&a, "full-path").unwrap_or("").to_string();
            }
        }
    });
    let opf = zip_file(bytes, &opf_path)?.ok_or("the EPUB's package file is missing")?;
    let base = opf_path.rsplit_once('/').map(|(b, _)| format!("{b}/")).unwrap_or_default();
    let (mut items, mut spine) = (std::collections::HashMap::new(), Vec::new());
    walk(&opf, |s| {
        if let Step::Open(n, a, _) = s {
            match n.as_str() {
                "item" => {
                    if let (Some(id), Some(href)) = (attr(&a, "id"), attr(&a, "href")) {
                        items.insert(id.to_string(), href.to_string());
                    }
                }
                "itemref" => spine.extend(attr(&a, "idref").map(str::to_string)),
                _ => {}
            }
        }
    });
    let mut out = String::new();
    for id in spine {
        let Some(href) = items.get(&id) else { continue };
        let href = percent_decode(href.split('#').next().unwrap_or(""));
        if let Some(page) = zip_file(bytes, &format!("{base}{href}"))? {
            out.push_str(&html_text(&page));
            out.push_str("\n\n");
        }
        if out.len() > MAX_TEXT * 2 {
            break;
        }
    }
    Ok(out)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A web page's visible text: scripts, styles and the head dropped, block elements on lines of
/// their own, entities decoded. Forgiving of HTML that is not well-formed XML.
pub fn html_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::new();
    // Inside a table row: its cells so far (block tags inside a cell are spaces, not lines).
    let mut row: Option<Vec<String>> = None;
    let mut i = 0;
    let bytes = html.as_bytes();
    while i < html.len() {
        if bytes[i] == b'<' {
            let Some(end) = html[i..].find('>').map(|e| i + e) else { break };
            let tag = lower[i + 1..end].trim_start_matches('/').split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("").to_string();
            let closing = lower[i + 1..].starts_with('/');
            // Skip what is never shown.
            if !closing && matches!(tag.as_str(), "script" | "style" | "head" | "noscript" | "svg" | "template") {
                let close = format!("</{tag}");
                i = lower[end..].find(&close).map(|j| end + j).and_then(|j| lower[j..].find('>').map(|k| j + k + 1)).unwrap_or(html.len());
                continue;
            }
            match (tag.as_str(), closing) {
                ("tr", false) => row = Some(Vec::new()),
                ("tr", true) => {
                    if let Some(cells) = row.take() {
                        let cells: Vec<String> = cells.iter().map(|c| c.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
                        out.push('\n');
                        out.push_str(&cells.join(" | "));
                        out.push('\n');
                    }
                }
                ("td" | "th", false) => {
                    if let Some(r) = row.as_mut() {
                        r.push(String::new());
                    }
                }
                (t, _) if matches!(t, "p" | "div" | "br" | "li" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "section" | "article" | "blockquote" | "pre" | "table" | "ul" | "ol" | "hr" | "header" | "footer") => match row.as_mut().and_then(|r| r.last_mut()) {
                    Some(cell) => cell.push(' '),
                    None => out.push('\n'),
                },
                _ => {}
            }
            i = end + 1;
            continue;
        }
        let next = html[i..].find('<').map(|n| i + n).unwrap_or(html.len());
        let text = decode_entities(&html[i..next]);
        match row.as_mut().and_then(|r| r.last_mut()) {
            Some(cell) => cell.push_str(&text),
            None => out.push_str(&text),
        }
        i = next;
    }
    out.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n")
}

fn decode_entities(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.find(';').filter(|e| *e <= 10);
        let decoded = end.and_then(|e| {
            let ent = &rest[1..e];
            match ent {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                "mdash" => Some('—'),
                "ndash" => Some('–'),
                "hellip" => Some('…'),
                "rsquo" => Some('’'),
                "lsquo" => Some('‘'),
                "rdquo" => Some('”'),
                "ldquo" => Some('“'),
                e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16).ok().and_then(char::from_u32),
                e if e.starts_with('#') => e[1..].parse().ok().and_then(char::from_u32),
                _ => None,
            }
        });
        match (decoded, end) {
            (Some(c), Some(e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// RTF: the text, without control words and the groups that hold no text (fonts, colours,
/// styles, pictures, document info).
fn rtf(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::new();
    // Per group: whether its text is skipped.
    let mut skip = vec![false];
    let mut uc_skip = 0usize;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        match c {
            '{' => {
                let parent = *skip.last().unwrap_or(&false);
                skip.push(parent);
                i += 1;
            }
            '}' => {
                skip.pop();
                if skip.is_empty() {
                    skip.push(false);
                }
                i += 1;
            }
            '\\' => {
                i += 1;
                if i >= b.len() {
                    break;
                }
                let n = b[i];
                if n.is_ascii_alphabetic() {
                    let start = i;
                    while i < b.len() && b[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    let word: String = b[start..i].iter().collect();
                    let mut num = String::new();
                    if i < b.len() && (b[i] == '-' || b[i].is_ascii_digit()) {
                        num.push(b[i]);
                        i += 1;
                        while i < b.len() && b[i].is_ascii_digit() {
                            num.push(b[i]);
                            i += 1;
                        }
                    }
                    if i < b.len() && b[i] == ' ' {
                        i += 1;
                    }
                    let skipping = *skip.last().unwrap_or(&false);
                    match word.as_str() {
                        "fonttbl" | "colortbl" | "stylesheet" | "info" | "pict" | "object" | "header" | "footer" | "listtable" | "listoverridetable" | "rsidtbl" | "generator" | "xmlnstbl" => {
                            if let Some(s) = skip.last_mut() {
                                *s = true;
                            }
                        }
                        "par" | "line" | "sect" | "page" if !skipping => out.push('\n'),
                        "tab" | "cell" if !skipping => out.push('\t'),
                        "row" if !skipping => out.push('\n'),
                        "uc" => uc_skip = num.parse().unwrap_or(1),
                        "u" if !skipping => {
                            if let Ok(v) = num.parse::<i32>() {
                                let v = if v < 0 { v + 65536 } else { v } as u32;
                                if let Some(ch) = char::from_u32(v) {
                                    out.push(ch);
                                }
                            }
                            // Skip the fallback character(s) that follow.
                            let mut k = 0;
                            while k < uc_skip.max(1) && i < b.len() {
                                if b[i] == '\\' && i + 3 < b.len() && b[i + 1] == '\'' {
                                    i += 4;
                                } else {
                                    i += 1;
                                }
                                k += 1;
                            }
                        }
                        _ => {}
                    }
                } else if n == '\'' {
                    // \'hh: a byte in the document's code page (Windows-1252 assumed).
                    let hex: String = b.get(i + 1..i + 3).map(|h| h.iter().collect()).unwrap_or_default();
                    i += 3;
                    if !*skip.last().unwrap_or(&false) {
                        if let Ok(v) = u8::from_str_radix(&hex, 16) {
                            out.push(cp1252(v));
                        }
                    }
                } else if n == '*' {
                    // {\* ...}: an optional destination, not text.
                    if let Some(s) = skip.last_mut() {
                        *s = true;
                    }
                    i += 1;
                } else {
                    // \\ \{ \} and the like: the character itself; \~ is a space.
                    if !*skip.last().unwrap_or(&false) {
                        out.push(match n {
                            '~' => ' ',
                            '-' | '_' => '-',
                            '\n' | '\r' => '\n',
                            o => o,
                        });
                    }
                    i += 1;
                }
            }
            '\r' | '\n' => i += 1,
            _ => {
                if !*skip.last().unwrap_or(&false) {
                    out.push(c);
                }
                i += 1;
            }
        }
    }
    out
}

fn cp1252(b: u8) -> char {
    const HIGH: [char; 32] = ['€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ'];
    match b {
        0x80..=0x9f => HIGH[(b - 0x80) as usize],
        _ => b as char,
    }
}

/// Whether a page's text is real text (a scanned page often has none, or a stray header).
fn has_text(t: &str) -> bool {
    t.chars().filter(|c| c.is_alphanumeric()).count() >= 16
}

/// A PDF with pages that have no text: every page, the scanned ones drawn as pictures. None:
/// every page has text (read as usual).
fn scanned_pdf(bytes: &[u8]) -> Result<Option<Extracted>, String> {
    let b = bytes.to_vec();
    let texts = match std::panic::catch_unwind(move || pdf_extract::extract_text_from_mem_by_pages(&b)) {
        Ok(Ok(t)) => Some(t),
        _ => None,
    };
    if texts.as_ref().is_some_and(|t| !t.is_empty() && t.iter().all(|p| has_text(p))) {
        return Ok(None);
    }
    let b = bytes.to_vec();
    let n = match std::panic::catch_unwind(move || hayro::hayro_syntax::Pdf::new(b).map(|p| p.pages().len())) {
        Ok(Ok(n)) => n,
        // Neither can read it: say so as before.
        _ => return match texts {
            Some(_) => Ok(None),
            None => Err("could not read the PDF (it may be damaged or use features Clamor cannot read)".into()),
        },
    };
    let text_of = |i: usize| texts.as_ref().and_then(|t| t.get(i)).filter(|t| has_text(t)).map(|t| tidy(t));
    let scans: Vec<usize> = (0..n).filter(|&i| text_of(i).is_none()).collect();
    let (draw, skipped) = scans.split_at(scans.len().min(MAX_SCANNED));
    let pictures = draw_pages(bytes, draw)?;
    let mut pages = Vec::new();
    let mut text = String::new();
    for i in 0..n {
        if let Some(t) = text_of(i) {
            text.push_str(&t);
            text.push('\n');
            pages.push(Page { page: i as u32 + 1, text: Some(t), picture: None });
        } else if let Some(k) = draw.iter().position(|&d| d == i) {
            pages.push(Page { page: i as u32 + 1, text: None, picture: Some(base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &pictures[k])) });
        }
    }
    Ok(Some(Extracted { text, kind: "PDF", truncated: false, pages, skipped: skipped.len() as u32 }))
}

/// Pages `which` (from 0) of a PDF as JPEGs, SCAN_SIDE on their longest side, on white.
fn draw_pages(bytes: &[u8], which: &[usize]) -> Result<Vec<Vec<u8>>, String> {
    let b = bytes.to_vec();
    let which = which.to_vec();
    let drawn = std::panic::catch_unwind(move || -> Result<Vec<Vec<u8>>, String> {
        let pdf = hayro::hayro_syntax::Pdf::new(b).map_err(|_| "could not draw the PDF's pages".to_string())?;
        let pages: Vec<_> = pdf.pages().iter().collect();
        let cache = hayro::RenderCache::new();
        let settings = hayro::hayro_interpret::InterpreterSettings::default();
        which
            .iter()
            .map(|&i| {
                let page = pages.get(i).ok_or("no such page")?;
                let (w, h) = page.render_dimensions();
                let k = SCAN_SIDE as f32 / w.max(h).max(1.0);
                let px = hayro::render(page, &cache, &settings, &hayro::RenderSettings::default(), &hayro::PixmapSettings { x_scale: k, y_scale: k, bg_color: hayro::vello_cpu::color::palette::css::WHITE });
                // Premultiplied RGBA on an opaque white page: the colour channels are the colours.
                let rgb: Vec<u8> = px.data_as_u8_slice().chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
                let mut out = Vec::new();
                let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85);
                image::ImageEncoder::write_image(enc, &rgb, px.width() as u32, px.height() as u32, image::ExtendedColorType::Rgb8).map_err(|e| format!("could not draw page {}: {e}", i + 1))?;
                Ok(out)
            })
            .collect()
    });
    drawn.unwrap_or_else(|_| Err("could not draw the PDF's pages (it may be damaged or use features Clamor cannot read)".into()))
}

/// PDF: the text layer. A malformed file can make the parser panic; that is caught and reported.
fn pdf(bytes: &[u8]) -> Result<String, String> {
    let b = bytes.to_vec();
    match std::panic::catch_unwind(move || pdf_extract::extract_text_from_mem(&b)) {
        Ok(Ok(t)) => Ok(t),
        Ok(Err(e)) => Err(format!("could not read the PDF: {e}")),
        Err(_) => Err("could not read the PDF (it may be damaged or use features Clamor cannot read)".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A PDF of pages in order: Some(text) a page with that text, None a page that is only a
    /// picture (a 64 x 64 grey checkerboard), as a scanner makes.
    fn pdf_of(pages: &[Option<&str>]) -> Vec<u8> {
        let mut objs: Vec<Vec<u8>> = Vec::new();
        let n = pages.len();
        // 1 catalog, 2 pages, 3 font, then per page: page, contents, (picture).
        let mut kids = Vec::new();
        let mut next = 4;
        let mut bodies = Vec::new();
        for p in pages {
            kids.push(format!("{next} 0 R"));
            let (page, contents, pic) = (next, next + 1, next + 2);
            next += if p.is_some() { 2 } else { 3 };
            match p {
                Some(t) => {
                    let s = format!("BT /F1 14 Tf 72 720 Td ({t}) Tj ET");
                    bodies.push((page, format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {contents} 0 R >>").into_bytes()));
                    bodies.push((contents, [format!("<< /Length {} >>\nstream\n", s.len()).into_bytes(), s.into_bytes(), b"\nendstream".to_vec()].concat()));
                }
                None => {
                    let s = "q 540 0 0 720 36 36 cm /Im1 Do Q";
                    let px: Vec<u8> = (0..64 * 64).map(|i| if ((i % 64) / 8 + (i / 64) / 8) % 2 == 0 { 40 } else { 220 }).collect();
                    bodies.push((page, format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /XObject << /Im1 {pic} 0 R >> >> /Contents {contents} 0 R >>").into_bytes()));
                    bodies.push((contents, [format!("<< /Length {} >>\nstream\n", s.len()).into_bytes(), s.as_bytes().to_vec(), b"\nendstream".to_vec()].concat()));
                    bodies.push((pic, [format!("<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n", px.len()).into_bytes(), px, b"\nendstream".to_vec()].concat()));
                }
            }
        }
        objs.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
        objs.push(format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")).into_bytes());
        objs.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec());
        bodies.sort_by_key(|b| b.0);
        objs.extend(bodies.into_iter().map(|b| b.1));
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut at = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            at.push(out.len());
            out.extend(format!("{} 0 obj\n", i + 1).bytes());
            out.extend(o);
            out.extend(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).bytes());
        for a in at {
            out.extend(format!("{a:010} 00000 n \n").bytes());
        }
        out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).bytes());
        out
    }

    #[test]
    fn scanned_pages_are_drawn_as_pictures_in_order() {
        // Before: a PDF with no text was refused ("a scanned PDF is pictures of pages").
        let letter = "Dear neighbour, the kettle you ordered has arrived at the shop today.";
        let e = extract("letter.pdf", &pdf_of(&[Some(letter), None, Some("Second letter page with more than enough words on it."), None])).unwrap();
        assert_eq!(e.kind, "PDF");
        assert_eq!(e.pages.iter().map(|p| (p.page, p.text.is_some(), p.picture.is_some())).collect::<Vec<_>>(), vec![(1, true, false), (2, false, true), (3, true, false), (4, false, true)]);
        assert!(e.pages[0].text.as_deref().unwrap().contains("kettle"), "{:?}", e.pages[0].text);
        assert!(e.text.contains("kettle") && e.text.contains("Second letter"), "text pages are also given as text: {:?}", e.text);
        let jpeg = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, e.pages[1].picture.as_ref().unwrap()).unwrap();
        let img = image::load_from_memory(&jpeg).unwrap();
        assert_eq!(img.height(), SCAN_SIDE, "drawn at the size pictures are kept");
        assert_eq!(img.width(), SCAN_SIDE * 612 / 792);
        // The checkerboard is drawn (dark and light squares), on a white page.
        let g = img.to_luma8();
        let (w, h) = (g.width(), g.height());
        assert!(g.get_pixel(5, 5)[0] > 245, "white margin");
        let inside: Vec<u8> = (0..20).map(|i| g.get_pixel(w / 4 + i * 30, h / 2)[0]).collect();
        assert!(inside.iter().any(|&v| v < 80) && inside.iter().any(|&v| v > 180), "{inside:?}");

        let only = extract("scan.pdf", &pdf_of(&[None])).unwrap();
        assert_eq!((only.pages.len(), only.text.as_str(), only.skipped), (1, "", 0));
        // A PDF with text on every page is read as before.
        let plain = extract("plain.pdf", &pdf_of(&[Some(letter)])).unwrap();
        assert!(plain.pages.is_empty() && plain.text.contains("kettle"));
    }

    #[test]
    fn at_most_fifty_scanned_pages_are_drawn() {
        let e = extract("long.pdf", &pdf_of(&vec![None; MAX_SCANNED + 3])).unwrap();
        assert_eq!(e.pages.len(), MAX_SCANNED);
        assert_eq!(e.skipped, 3);
        assert_eq!(e.pages.last().unwrap().page, MAX_SCANNED as u32);
    }

    #[test]
    fn a_stray_header_is_not_a_text_page() {
        assert!(!has_text("  12  \n  Page 3 "));
        assert!(has_text("The kettle has arrived at the shop."));
    }

    fn zipped(files: &[(&str, &str)]) -> Vec<u8> {
        let mut buf = std::io::Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            for (name, body) in files {
                z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
                z.write_all(body.as_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        buf.into_inner()
    }

    #[test]
    fn word_documents() {
        let doc = r#"<w:document xmlns:w="w"><w:body><w:p><w:r><w:t>Shopping list</w:t></w:r></w:p><w:p><w:r><w:t xml:space="preserve">Eggs &amp; </w:t></w:r><w:r><w:t>milk</w:t></w:r></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Item</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Qty</w:t></w:r></w:p></w:tc></w:tr><w:tr><w:tc><w:p><w:r><w:t>Bread</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>2</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>"#;
        let e = extract("list.docx", &zipped(&[("word/document.xml", doc)])).unwrap();
        assert_eq!(e.text, "Shopping list\nEggs & milk\nItem | Qty\nBread | 2", "{}", e.text);
        assert_eq!(e.kind, "Word document");
    }

    #[test]
    fn spreadsheets() {
        let shared = r#"<sst><si><t>Name</t></si><si><t>Age</t></si><si><t>Ann, Jr.</t></si></sst>"#;
        let book = r#"<workbook><sheets><sheet name="People" sheetId="1"/></sheets></workbook>"#;
        let sheet = r#"<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>41</v></c></row></sheetData></worksheet>"#;
        let e = extract("p.xlsx", &zipped(&[("xl/sharedStrings.xml", shared), ("xl/workbook.xml", book), ("xl/worksheets/sheet1.xml", sheet)])).unwrap();
        assert_eq!(e.text, "## People\nName,Age\n\"Ann, Jr.\",41");
        let ods = r#"<office:document-content><table:table table:name="Budget"><table:table-row><table:table-cell><text:p>Rent</text:p></table:table-cell><table:table-cell table:number-columns-repeated="2"><text:p>900</text:p></table:table-cell></table:table-row></table:table></office:document-content>"#;
        assert_eq!(extract("b.ods", &zipped(&[("content.xml", ods)])).unwrap().text, "## Budget\nRent,900,900");
    }

    #[test]
    fn slides_and_opendocument_text() {
        let s1 = r#"<p:sld><a:p><a:r><a:t>Welcome</a:t></a:r></a:p><a:p><a:r><a:t>to Clamor</a:t></a:r></a:p></p:sld>"#;
        let s10 = r#"<p:sld><a:p><a:r><a:t>The end</a:t></a:r></a:p></p:sld>"#;
        let e = extract("deck.pptx", &zipped(&[("ppt/slides/slide10.xml", s10), ("ppt/slides/slide1.xml", s1)])).unwrap();
        assert_eq!(e.text, "## Slide 1\nWelcome\nto Clamor\n\n## Slide 10\nThe end", "slides in number order, not name order");
        let odt = r#"<office:document-content><text:h>Title</text:h><text:p>One<text:s text:c="2"/>two<text:tab/>three</text:p></office:document-content>"#;
        assert_eq!(extract("n.odt", &zipped(&[("content.xml", odt)])).unwrap().text, "Title\nOne  two\tthree");
    }

    #[test]
    fn books_and_web_pages() {
        let container = r#"<container><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>"#;
        let opf = r#"<package><manifest><item id="c2" href="ch%202.xhtml"/><item id="c1" href="ch1.xhtml"/></manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>"#;
        let ch1 = "<html><head><title>x</title><style>p{}</style></head><body><h1>Chapter 1</h1><p>It began.</p></body></html>";
        let ch2 = "<html><body><p>It ended &amp; that was&nbsp;that.</p><script>alert(1)</script></body></html>";
        let e = extract("b.epub", &zipped(&[("META-INF/container.xml", container), ("OEBPS/book.opf", opf), ("OEBPS/ch1.xhtml", ch1), ("OEBPS/ch 2.xhtml", ch2)])).unwrap();
        assert_eq!(e.text, "Chapter 1\n\nIt began.\n\nIt ended & that was that.");
        let page = "<html><body><table><tr><td>a</td><td>b</td></tr></table><p>Caf&eacute; &#233; &#x2013; ok</p></body></html>";
        assert!(extract("p.html", page.as_bytes()).unwrap().text.contains("é – ok"));
    }

    #[test]
    fn rtf_documents() {
        let src = r"{\rtf1\ansi{\fonttbl{\f0 Times;}}{\colortbl;\red0\green0\blue0;}{\*\generator Word;}\f0 Hello \b world\b0 !\par Caf\'e9 \u8364? price\par}";
        assert_eq!(extract("n.rtf", src.as_bytes()).unwrap().text, "Hello world!\nCafé € price");
    }

    /// Real files made by office software (CLAMOR_DOCS_DIR=<folder>; skipped without): every
    /// supported file in it must give text.
    #[test]
    fn real_documents() {
        let Ok(dir) = std::env::var("CLAMOR_DOCS_DIR") else { return };
        let mut seen = 0;
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if supported(&name).is_none() {
                continue;
            }
            let e = extract(&name, &std::fs::read(entry.path()).unwrap()).unwrap_or_else(|err| panic!("{name}: {err}"));
            eprintln!("--- {name} ({}): {}", e.kind, e.text.replace('\n', " / ").chars().take(160).collect::<String>());
            seen += 1;
        }
        assert!(seen > 0);
    }

    #[test]
    fn limits_and_failures() {
        assert!(supported("notes.txt").is_none(), "plain text is read by the browser");
        assert!(extract("x.docx", b"not a zip").unwrap_err().contains("not a valid document"));
        assert!(extract("x.pdf", b"%PDF-1.4 nonsense").is_err());
        let big = format!("<html><body><p>{}</p></body></html>", "word ".repeat(150_000));
        let e = extract("big.html", big.as_bytes()).unwrap();
        assert!(e.truncated && e.text.len() <= MAX_TEXT);
    }
}
