use anyhow::{anyhow, Result};
use std::path::Path;

/// Pure-Rust, zero-dependency wrapper around Telegram's `tinyasr` (INT4 `.tzf` models).
///
/// Uses a simple PCM buffer + fresh `tinyasr::Session` per decode so no self-referential
/// lifetimes or `unsafe` code are needed. Because `tinyasr` runs at ~50-150x realtime on CPU,
/// re-decoding an utterance window takes only tens of milliseconds.
pub struct TinyAsrBackend {
    models: tinyasr::Models,
    lang: String,
    model_label: String,
    stream_active: bool,
    pcm: Vec<f32>,
    voiced_samples: usize,
    last_decoded_len: usize,
    current_text: String,
}

impl TinyAsrBackend {
    pub fn load(asr_path: &Path, vad_path: &Path, n_threads: i32) -> Result<Self> {
        if !asr_path.is_file() {
            return Err(anyhow!("TinyASR model not found at {}", asr_path.display()));
        }
        if !vad_path.is_file() {
            return Err(anyhow!(
                "Silero VAD ONNX not found at {} (required by TinyASR)",
                vad_path.display()
            ));
        }

        let mut models = tinyasr::Models::load_file(asr_path, vad_path)
            .map_err(|e| anyhow!("tinyasr load failed for {}: {e}", asr_path.display()))?;
        models.set_threads(n_threads.clamp(1, 8) as usize);

        let langs = models.langs();
        let lang = pick_default_lang(&langs, asr_path);
        let stem = asr_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("tinyasr");
        let model_label = format!("TinyASR ({stem}, {lang})");

        Ok(Self {
            models,
            lang,
            model_label,
            stream_active: false,
            pcm: Vec::new(),
            voiced_samples: 0,
            last_decoded_len: 0,
            current_text: String::new(),
        })
    }

    pub fn model_label(&self) -> &str {
        &self.model_label
    }

    pub fn version(&self) -> String {
        format!("tinyasr-v{}", tinyasr::version())
    }

    pub fn begin_stream(&mut self) {
        self.pcm.clear();
        self.voiced_samples = 0;
        self.last_decoded_len = 0;
        self.current_text.clear();
        self.stream_active = true;
    }

    pub fn feed_voiced(&mut self, samples_16k: &[f32], voiced: bool) -> Result<String> {
        if !self.stream_active {
            self.begin_stream();
        }
        if samples_16k.is_empty() {
            return Ok(self.current_text.clone());
        }

        self.pcm.extend_from_slice(samples_16k);
        if voiced {
            self.voiced_samples += samples_16k.len();
        }

        // Cap buffer at 20 seconds @ 16 kHz to keep memory tiny
        const MAX_SAMPLES: usize = 320_000;
        if self.pcm.len() > MAX_SAMPLES {
            let excess = self.pcm.len() - MAX_SAMPLES;
            self.pcm.drain(..excess);
            self.last_decoded_len = self.last_decoded_len.saturating_sub(excess);
        }

        // Decode partials every ~0.6 s of new audio once >= 0.3 s of speech is detected
        if self.voiced_samples >= 4_800 && self.pcm.len().saturating_sub(self.last_decoded_len) >= 9_600 {
            self.current_text = self.decode_buffer()?;
            self.last_decoded_len = self.pcm.len();
        }

        Ok(self.current_text.clone())
    }

    pub fn finalize(&mut self) -> Result<String> {
        if !self.stream_active {
            return Ok(String::new());
        }
        if self.voiced_samples >= 2_400 && self.pcm.len() > self.last_decoded_len {
            if let Ok(text) = self.decode_buffer() {
                self.current_text = text;
            }
        }
        let out = self.current_text.trim().to_string();
        self.reset();
        Ok(out)
    }

    pub fn reset(&mut self) {
        self.pcm.clear();
        self.voiced_samples = 0;
        self.last_decoded_len = 0;
        self.current_text.clear();
        self.stream_active = false;
    }

    pub fn current_text(&self) -> String {
        self.current_text.clone()
    }

    fn decode_buffer(&self) -> Result<String> {
        let mut session = tinyasr::Session::new(&self.models, &self.lang, Default::default())
            .map_err(|e| anyhow!("tinyasr session error: {e}"))?;

        let mut committed: Vec<tinyasr::Word> = Vec::new();
        let mut partial_open: Vec<tinyasr::Word> = Vec::new();
        let mut partial_tail: Vec<tinyasr::Word> = Vec::new();

        for ev in session.push(&self.pcm).into_iter().chain(session.finish()) {
            match ev {
                tinyasr::Event::Commit(words) => committed.extend(words),
                tinyasr::Event::Replace(words) => committed = words,
                tinyasr::Event::Partial { open, tail } => {
                    partial_open = open;
                    partial_tail = tail;
                }
                tinyasr::Event::Eou { .. } => {}
            }
        }

        let mut all = committed;
        all.extend(partial_open);
        all.extend(partial_tail);
        Ok(join_words(&all))
    }
}

fn pick_default_lang(langs: &[&str], asr_path: &Path) -> String {
    let lower = asr_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    for preferred in ["en", "hi", "ur"] {
        if lower.starts_with(preferred) {
            if let Some(found) = langs.iter().find(|l| l.eq_ignore_ascii_case(preferred)) {
                return (*found).to_string();
            }
        }
    }
    for preferred in ["hi", "en", "ur"] {
        if let Some(found) = langs.iter().find(|l| l.eq_ignore_ascii_case(preferred)) {
            return (*found).to_string();
        }
    }
    langs.first().copied().unwrap_or("en").to_string()
}

fn join_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for w in words {
        let t = w.text.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(t);
    }
    out.trim().to_string()
}
