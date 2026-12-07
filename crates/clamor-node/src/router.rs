//! "Auto": with several models running, each question goes to the model that suits it: quick,
//! simple ones to the fastest, demanding ones (code, maths, reasoning, documents, long questions
//! or long conversations) to the most capable (the most parameters). A few rules on the question
//! itself, no extra model call, so no delay; the reply says which model answered.
use crate::coordinator::Swarm;

/// The choice a chat or an app names to let Clamor pick.
pub const AUTO: &str = "auto";

pub fn is_auto(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case(AUTO)
}

/// Words that mark a question as needing the most capable model.
const DEMANDING: &[&str] = &[
    "explain", "why", "compare", "analy", "prove", "proof", "derive", "step by step", "reason", "debug", "refactor", "implement",
    "algorithm", "function", "code", "script", "program", "regex", "sql", "calculate", "solve", "equation", "math", "integral",
    "essay", "summar", "translate", "review", "plan ", "design", "architect", "strategy", "pros and cons", "difference between",
];

/// Whether `question` (with `history` earlier messages in the conversation) wants the most
/// capable model rather than the fastest.
pub fn demanding(question: &str, history: usize) -> bool {
    let q = question.to_lowercase();
    let words = q.split_whitespace().count();
    words > 60
        || history > 8
        || q.contains("--- file: ")
        || q.contains("```")
        || q.lines().any(|l| l.starts_with("    ") || l.contains("fn ") || l.contains("def ") || l.contains("=>") || l.ends_with('{') || l.ends_with(';'))
        || DEMANDING.iter().any(|w| q.contains(w))
}

/// The running model Auto sends `question` to: of those that can answer now, the fastest for a
/// simple one, the most capable for a demanding one. None when none can answer.
pub fn choose(sw: &Swarm, question: &str, history: usize) -> Option<String> {
    let ready: Vec<_> = sw.text_models().into_iter().filter(|p| sw.pipelines.iter().any(|c| c.group == p.group && c.can_take(sw))).collect();
    let params = |p: &crate::pipeline::Pipeline| p.spec.as_ref().map(|s| s.params_b).unwrap_or(0.0);
    let pick = if demanding(question, history) {
        ready.iter().max_by(|a, b| params(a).total_cmp(&params(b)))
    } else {
        // Fastest: the best speed among its copies; equal, the smaller.
        let speed = |p: &crate::pipeline::Pipeline| sw.pipelines.iter().filter(|c| c.group == p.group).map(|c| c.speed_hint).fold(0.0, f64::max);
        ready.iter().max_by(|a, b| speed(a).total_cmp(&speed(b)).then(params(b).total_cmp(&params(a))))
    };
    pick.map(|p| p.model.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_questions_and_demanding_ones() {
        for q in ["What's the capital of France?", "hi!", "Thanks, that's great", "How tall is Mount Everest?", "Tell me a joke"] {
            assert!(!demanding(q, 2), "{q}");
        }
        for q in [
            "Explain how vaccines train the immune system",
            "Why is the sky blue?",
            "Write a Python function that reverses a list",
            "Can you debug this?\n```\nlet x = 1\n```",
            "Solve 3x + 5 = 20",
            "Compare Rust and Go for a web server",
            "Summarize this:\n--- file: notes.txt ---\nstuff\n--- end of notes.txt ---",
        ] {
            assert!(demanding(q, 2), "{q}");
        }
        assert!(demanding("ok and then?", 12), "a long conversation");
        assert!(demanding(&"word ".repeat(80), 0), "a long question");
        assert!(is_auto("Auto") && is_auto(" auto ") && !is_auto("qwen3"));
    }
}
