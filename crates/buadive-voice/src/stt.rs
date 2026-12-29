//! Speech-to-text engines that need no local model download.
//!
//! Two routes, chosen in Settings (`VoiceConfig::stt_backend`):
//! - TinyAsr: Telegram's TinyASR. The English pack and its library ship
//!   inside the app (see build.rs); another language pack is fetched
//!   once, automatically, on first use. Nothing for the user to install.
//! - ApiKey: each utterance goes to Groq Whisper, Deepgram, or Sarvam
//!   Saaras (best for Hindi/Hinglish) with the
//!   user's own key. No model on this computer at all.
//! The older downloadable local models stay available as `Local`.

use crate::ffi::TranscribeEngine;
use anyhow::{anyhow, Context, Result};
use buadive_core::{SttApiProvider, SttBackend, VoiceConfig};
use std::ffi::{c_char, c_float, c_uint, c_void, CString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const TINYASR_DLL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tinyasr.dll"));
const TINYASR_EN_PACK_GZ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/en-ru-uk.tzf.gz"));
const TINYASR_VAD_GZ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/silero_vad.onnx.gz"));

/// Pinned TinyASR revision, same pin TalonClip verified.
const TINYASR_BASE: &str =
    "https://huggingface.co/TelegramMessenger/TinyASR/resolve/7a22af6ecb5b28aab96afb92be6b528b079a4d7d/models/";

pub enum SttEngine {
    TinyAsr(Box<TinyAsrEngine>),
    Api(Box<ApiEngine>),
    Local(Box<TranscribeEngine>),
}

impl SttEngine {
    pub fn load_for_voice(cfg: &VoiceConfig) -> Result<Self> {
        match cfg.stt_backend {
            SttBackend::TinyAsr => Ok(Self::TinyAsr(Box::new(TinyAsrEngine::load(cfg)?))),
            SttBackend::ApiKey => Ok(Self::Api(Box::new(ApiEngine::load(cfg)?))),
            SttBackend::Local => Ok(Self::Local(Box::new(TranscribeEngine::load_for_voice(cfg)?))),
        }
    }

    pub fn model_label(&self) -> &str {
        match self {
            Self::TinyAsr(e) => &e.label,
            Self::Api(e) => &e.label,
            Self::Local(e) => e.model_label(),
        }
    }

    pub fn version(&self) -> &str {
        match self {
            Self::TinyAsr(_) => "TinyASR",
            Self::Api(_) => "cloud",
            Self::Local(e) => e.version(),
        }
    }

    pub fn allows_fuzzy_names(&self) -> bool {
        match self {
            Self::Local(e) => e.allows_fuzzy_names(),
            _ => true,
        }
    }

    pub(crate) fn decoded_through_pause(&self) -> bool {
        match self {
            #[cfg(target_os = "linux")]
            Self::Local(e) => e.decoded_through_pause(),
            #[cfg(not(target_os = "linux"))]
            Self::Local(_) => false,
            _ => false,
        }
    }

    pub fn begin_stream(&mut self) -> Result<()> {
        match self {
            Self::TinyAsr(e) => e.begin_stream(),
            Self::Api(e) => e.begin_stream(),
            Self::Local(e) => e.begin_stream(),
        }
    }

    pub fn feed_voiced(&mut self, samples_16k: &[f32], voiced: bool) -> Result<String> {
        match self {
            Self::TinyAsr(e) => e.feed_voiced(samples_16k),
            Self::Api(e) => e.feed_voiced(samples_16k),
            Self::Local(e) => e.feed_voiced(samples_16k, voiced),
        }
    }

    pub fn finalize(&mut self) -> Result<String> {
        match self {
            Self::TinyAsr(e) => e.finalize(),
            Self::Api(e) => e.finalize(),
            Self::Local(e) => e.finalize(),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::TinyAsr(e) => e.reset(),
            Self::Api(e) => e.reset(),
            Self::Local(e) => e.reset(),
        }
    }
}

// ---------------------------------------------------------------- TinyASR

type LoadFile = unsafe extern "C" fn(*const c_char, *const c_char, *mut c_char, usize) -> *mut c_void;
type FileNew = unsafe extern "C" fn(*mut c_void, *const c_char, c_uint, *mut c_char, usize) -> *mut c_void;
type FilePush = unsafe extern "C" fn(*mut c_void, *const c_float, usize);
type FileFinish = unsafe extern "C" fn(*mut c_void);
type FileNext = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FreeFn = unsafe extern "C" fn(*mut c_void);

pub struct TinyAsrEngine {
    label: String,
    language: String,
    _lib: libloading::Library,
    models: *mut c_void,
    session: *mut c_void,
    file_new: FileNew,
    file_push: FilePush,
    file_finish: FileFinish,
    file_next: FileNext,
    file_free: FreeFn,
    free: FreeFn,
    words: Vec<String>,
    pending: Vec<f32>,
}

// The engine lives on the single voice worker thread.
unsafe impl Send for TinyAsrEngine {}

fn tinyasr_dir() -> Result<PathBuf> {
    let base = buadive_core::paths::local_data_root()
        .ok_or_else(|| anyhow!("no local data folder for TinyASR"))?;
    let dir = base.join("BUADive-Computer").join("tinyasr");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn write_if_missing(path: &Path, bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let current = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    if current != bytes.len() as u64 {
        std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

fn gunzip_to(gz: &[u8], path: &Path) -> Result<()> {
    if gz.is_empty() || path.is_file() {
        return Ok(());
    }
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(gz).read_to_end(&mut out)?;
    std::fs::write(path, out)?;
    Ok(())
}

fn download_gz(url: &str, path: &Path) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    let url_owned = url.to_string();
    let bytes = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async move {
            reqwest::Client::builder()
                .timeout(Duration::from_secs(300))
                .build()?
                .get(&url_owned)
                .send()
                .await
                .with_context(|| format!("downloading {url_owned}"))?
                .error_for_status()?
                .bytes()
                .await
                .map_err(anyhow::Error::from)
        })?;
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(&bytes[..]).read_to_end(&mut out)?;
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Puts the bundled library and pack on disk, or fetches a pack that is
/// not bundled. Returns (dll, pack, vad) paths ready to load.
fn ensure_tinyasr_files(pack: &str) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let dir = tinyasr_dir()?;
    let dll = dir.join("tinyasr.dll");
    write_if_missing(&dll, TINYASR_DLL)?;
    if !dll.is_file() {
        // Development builds without the bundled library can use one
        // placed next to the executable.
        if let Ok(exe) = std::env::current_exe() {
            if let Some(beside) = exe.parent().map(|d| d.join("tinyasr.dll")) {
                if beside.is_file() {
                    return ensure_pack(dir, pack, beside);
                }
            }
        }
        return Err(anyhow!(
            "TinyASR library is not bundled in this build. Choose the Speech API key backend in Settings, or use the official Windows build."
        ));
    }
    ensure_pack(dir, pack, dll)
}

fn ensure_pack(dir: PathBuf, pack: &str, dll: PathBuf) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let vad = dir.join("silero_vad.onnx");
    gunzip_to(TINYASR_VAD_GZ, &vad)?;
    if !vad.is_file() {
        download_gz(&format!("{TINYASR_BASE}silero_vad.onnx.gz"), &vad)?;
    }
    let pack_path = dir.join(format!("{pack}.tzf"));
    if pack == "en-ru-uk" {
        gunzip_to(TINYASR_EN_PACK_GZ, &pack_path)?;
    }
    if !pack_path.is_file() {
        download_gz(&format!("{TINYASR_BASE}{pack}.tzf.gz"), &pack_path)
            .with_context(|| format!("fetching TinyASR pack {pack}"))?;
    }
    Ok((dll, pack_path, vad))
}

impl TinyAsrEngine {
    fn load(cfg: &VoiceConfig) -> Result<Self> {
        let pack = if cfg.tinyasr_pack.trim().is_empty() { "en-ru-uk" } else { cfg.tinyasr_pack.trim() };
        let (dll, pack_path, vad) = ensure_tinyasr_files(pack)?;
        unsafe {
            let lib = libloading::Library::new(&dll)
                .with_context(|| format!("loading {}", dll.display()))?;
            let load_file: LoadFile = *lib.get(b"tinyasr_load_file\0")?;
            let file_new: FileNew = *lib.get(b"tinyasr_file_new\0")?;
            let file_push: FilePush = *lib.get(b"tinyasr_file_push\0")?;
            let file_finish: FileFinish = *lib.get(b"tinyasr_file_finish\0")?;
            let file_next: FileNext = *lib.get(b"tinyasr_file_next\0")?;
            let file_free: FreeFn = *lib.get(b"tinyasr_file_free\0")?;
            let free: FreeFn = *lib.get(b"tinyasr_free\0")?;
            let pack_c = CString::new(pack_path.to_string_lossy().as_bytes())?;
            let vad_c = CString::new(vad.to_string_lossy().as_bytes())?;
            let mut err = [0u8; 512];
            let models = load_file(pack_c.as_ptr(), vad_c.as_ptr(), err.as_mut_ptr() as *mut c_char, err.len());
            if models.is_null() {
                let msg = String::from_utf8_lossy(&err).trim_matches('\0').trim().to_string();
                return Err(anyhow!("TinyASR pack {pack} could not load: {msg}"));
            }
            Ok(Self {
                label: format!("Telegram TinyASR ({pack})"),
                language: if cfg.stt_language.trim().is_empty() { "en".into() } else { cfg.stt_language.trim().into() },
                _lib: lib,
                models,
                session: std::ptr::null_mut(),
                file_new,
                file_push,
                file_finish,
                file_next,
                file_free,
                free,
                words: Vec::new(),
                pending: Vec::new(),
            })
        }
    }

    fn drain_words(&mut self) {
        unsafe {
            loop {
                let raw = (self.file_next)(self.session);
                if raw.is_null() {
                    break;
                }
                let text = std::ffi::CStr::from_ptr(raw).to_string_lossy().into_owned();
                if let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(&text) {
                    for item in items {
                        if let Some(w) = item.get("text").and_then(|v| v.as_str()) {
                            let w = w.trim();
                            if !w.is_empty() {
                                self.words.push(w.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    fn begin_stream(&mut self) -> Result<()> {
        self.reset();
        let lang = CString::new(self.language.as_bytes())?;
        let mut err = [0u8; 512];
        self.session = unsafe {
            (self.file_new)(self.models, lang.as_ptr(), 5, err.as_mut_ptr() as *mut c_char, err.len())
        };
        if self.session.is_null() {
            let msg = String::from_utf8_lossy(&err).trim_matches('\0').trim().to_string();
            return Err(anyhow!("TinyASR could not start: {msg}"));
        }
        Ok(())
    }

    fn feed_voiced(&mut self, samples_16k: &[f32]) -> Result<String> {
        if self.session.is_null() {
            self.begin_stream()?;
        }
        self.pending.extend_from_slice(samples_16k);
        // Push in ~0.5s chunks so partial words appear while speaking.
        while self.pending.len() >= 8_000 {
            let chunk: Vec<f32> = self.pending.drain(..8_000).collect();
            unsafe { (self.file_push)(self.session, chunk.as_ptr(), chunk.len()) };
            self.drain_words();
        }
        Ok(self.words.join(" "))
    }

    fn finalize(&mut self) -> Result<String> {
        if self.session.is_null() {
            return Ok(self.words.join(" "));
        }
        if !self.pending.is_empty() {
            let chunk = std::mem::take(&mut self.pending);
            unsafe { (self.file_push)(self.session, chunk.as_ptr(), chunk.len()) };
        }
        unsafe { (self.file_finish)(self.session) };
        self.drain_words();
        Ok(self.words.join(" "))
    }

    fn reset(&mut self) {
        if !self.session.is_null() {
            unsafe { (self.file_free)(self.session) };
            self.session = std::ptr::null_mut();
        }
        self.words.clear();
        self.pending.clear();
    }
}

impl Drop for TinyAsrEngine {
    fn drop(&mut self) {
        self.reset();
        if !self.models.is_null() {
            unsafe { (self.free)(self.models) };
            self.models = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------- API key

pub struct ApiEngine {
    label: String,
    provider: SttApiProvider,
    api_key: String,
    language: String,
    pcm: Vec<f32>,
    partial: String,
    last_partial_at: Option<Instant>,
}

impl ApiEngine {
    fn load(cfg: &VoiceConfig) -> Result<Self> {
        let key = cfg.stt_api_key.trim().to_string();
        if key.is_empty() {
            return Err(anyhow!(
                "No speech-to-text API key yet. Add a Groq, Deepgram, or Sarvam key in Settings, or switch back to Telegram TinyASR."
            ));
        }
        Ok(Self {
            label: format!("{} (API key)", cfg.stt_api_provider.label()),
            provider: cfg.stt_api_provider,
            api_key: key,
            language: if cfg.stt_language.trim().is_empty() { "en".into() } else { cfg.stt_language.trim().into() },
            pcm: Vec::new(),
            partial: String::new(),
            last_partial_at: None,
        })
    }

    fn begin_stream(&mut self) -> Result<()> {
        self.reset();
        Ok(())
    }

    fn feed_voiced(&mut self, samples_16k: &[f32]) -> Result<String> {
        self.pcm.extend_from_slice(samples_16k);
        // A partial every few seconds keeps mid-flight steering alive
        // without spending the key on every frame.
        let due = self.last_partial_at.map(|t| t.elapsed() >= Duration::from_millis(2_500)).unwrap_or(true);
        if due && self.pcm.len() >= 16_000 {
            self.last_partial_at = Some(Instant::now());
            if let Ok(text) = self.transcribe(&self.pcm.clone()) {
                if !text.trim().is_empty() {
                    self.partial = text.trim().to_string();
                }
            }
        }
        Ok(self.partial.clone())
    }

    fn finalize(&mut self) -> Result<String> {
        if self.pcm.len() < 4_000 {
            return Ok(self.partial.clone());
        }
        let text = self.transcribe(&self.pcm.clone())?;
        Ok(if text.trim().is_empty() { self.partial.clone() } else { text.trim().to_string() })
    }

    fn reset(&mut self) {
        self.pcm.clear();
        self.partial.clear();
        self.last_partial_at = None;
    }

    fn transcribe(&self, pcm: &[f32]) -> Result<String> {
        let wav = wav_16k_mono(pcm);
        let pcm_len = pcm.len();
        let wav_tail = if pcm_len > 29 * 16_000 {
            wav_16k_mono(&pcm[pcm_len - 29 * 16_000..])
        } else {
            Vec::new()
        };
        let provider = self.provider;
        let api_key = self.api_key.clone();
        let language = self.language.clone();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async move {
                let client = reqwest::Client::builder()
                    .timeout(Duration::from_secs(30))
                    .build()?;
                match provider {
                    SttApiProvider::Groq => {
                        let boundary = "buadive-stt-boundary-7f3a";
                        let mut body = Vec::new();
                        let field = |body: &mut Vec<u8>, name: &str, value: &str| {
                            body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
                        };
                        field(&mut body, "model", "whisper-large-v3-turbo");
                        field(&mut body, "language", &language);
                        field(&mut body, "response_format", "json");
                        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
                        body.extend_from_slice(&wav);
                        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                        let resp = client
                            .post("https://api.groq.com/openai/v1/audio/transcriptions")
                            .bearer_auth(&api_key)
                            .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
                            .body(body)
                            .send()
                            .await
                            .context("Groq speech request failed")?;
                        let status = resp.status();
                        let body: serde_json::Value = resp.json().await.context("Groq speech reply was not JSON")?;
                        if !status.is_success() {
                            return Err(anyhow!("Groq speech API returned {status}"));
                        }
                        Ok(body.get("text").and_then(|v| v.as_str()).unwrap_or_default().to_string())
                    }
                    SttApiProvider::Deepgram => {
                        let url = format!(
                            "https://api.deepgram.com/v1/listen?model=nova-3&language={language}&smart_format=true"
                        );
                        let resp = client
                            .post(url)
                            .header("Authorization", format!("Token {api_key}"))
                            .header("Content-Type", "audio/wav")
                            .body(wav)
                            .send()
                            .await
                            .context("Deepgram speech request failed")?;
                        let status = resp.status();
                        let body: serde_json::Value = resp.json().await.context("Deepgram speech reply was not JSON")?;
                        if !status.is_success() {
                            return Err(anyhow!("Deepgram speech API returned {status}"));
                        }
                        Ok(body
                            .pointer("/results/channels/0/alternatives/0/transcript")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default()
                            .to_string())
                    }
                    SttApiProvider::Sarvam => {
                        // Sarvam Saaras: strongest Hindi/Hinglish route.
                        // REST cap is 30s per request, so send at most the
                        // last 29 seconds; partials already ran every 2.5s.
                        let max = 29 * 16_000;
                        let tail = if pcm_len > max { &wav_tail } else { &wav };
                        let language_code = sarvam_language_code(&language);
                        let boundary = "buadive-stt-boundary-7f3a";
                        let mut body = Vec::new();
                        let field = |body: &mut Vec<u8>, name: &str, value: &str| {
                            body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
                        };
                        field(&mut body, "model", "saaras:v4");
                        field(&mut body, "mode", "codemix");
                        field(&mut body, "language_code", &language_code);
                        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
                        body.extend_from_slice(tail);
                        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
                        let resp = client
                            .post("https://api.sarvam.ai/speech-to-text")
                            .header("api-subscription-key", &api_key)
                            .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
                            .body(body)
                            .send()
                            .await
                            .context("Sarvam speech request failed")?;
                        let status = resp.status();
                        let body: serde_json::Value = resp.json().await.context("Sarvam speech reply was not JSON")?;
                        if !status.is_success() {
                            return Err(anyhow!("Sarvam speech API returned {status}"));
                        }
                        Ok(body.get("transcript").and_then(|v| v.as_str()).unwrap_or_default().to_string())
                    }
                }
            })
    }
}


/// Sarvam wants BCP-47 codes (hi-IN, en-IN); config stores short codes.
fn sarvam_language_code(language: &str) -> String {
    match language.trim().to_ascii_lowercase().as_str() {
        "hi" => "hi-IN".into(),
        "en" => "en-IN".into(),
        other if other.contains('-') => other.to_string(),
        _ => "unknown".into(),
    }
}

/// 16 kHz mono 16-bit WAV, the shape both APIs accept.
fn wav_16k_mono(pcm: &[f32]) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&16_000u32.to_le_bytes());
    out.extend_from_slice(&32_000u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in pcm {
        let v = (s.clamp(-1.0, 1.0) * 32_767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_is_16k_mono() {
        let wav = wav_16k_mono(&[0.0; 16_000]);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(wav.len(), 44 + 32_000);
    }


    #[test]
    fn sarvam_language_codes() {
        assert_eq!(sarvam_language_code("hi"), "hi-IN");
        assert_eq!(sarvam_language_code("en"), "en-IN");
        assert_eq!(sarvam_language_code("hi-IN"), "hi-in");
        assert_eq!(sarvam_language_code(""), "unknown");
    }

    #[test]
    fn api_engine_needs_a_key() {
        let cfg = VoiceConfig { stt_backend: SttBackend::ApiKey, ..Default::default() };
        assert!(ApiEngine::load(&cfg).is_err());
    }
}
