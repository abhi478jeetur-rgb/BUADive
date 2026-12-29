use anyhow::{anyhow, Result};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Cloud STT backend powered by Groq Whisper (`whisper-large-v3-turbo`).
///
/// Reads `GROQ_API_KEY` from the environment (never stored in the repo).
/// Encodes buffered 16 kHz mono f32 PCM as a temporary WAV file and posts it
/// via the system `curl` binary to Groq's OpenAI-compatible transcription API.
/// Zero extra Cargo dependencies, zero local model RAM, ~0.2-0.4s latency.
pub struct GroqWhisperBackend {
    api_key: String,
    model: String,
    model_label: String,
    stream_active: bool,
    pcm: Vec<f32>,
    voiced_samples: usize,
    current_text: String,
}

impl GroqWhisperBackend {
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("GROQ_API_KEY").ok()?;
        let api_key = api_key.trim().to_string();
        if api_key.is_empty() {
            return None;
        }
        let model = std::env::var("GROQ_STT_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "whisper-large-v3-turbo".to_string());
        let model_label = format!("Groq Cloud ({model})");
        Some(Self {
            api_key,
            model,
            model_label,
            stream_active: false,
            pcm: Vec::new(),
            voiced_samples: 0,
            current_text: String::new(),
        })
    }

    pub fn model_label(&self) -> &str {
        &self.model_label
    }

    pub fn version(&self) -> String {
        "groq-cloud".to_string()
    }

    pub fn begin_stream(&mut self) {
        self.pcm.clear();
        self.voiced_samples = 0;
        self.current_text.clear();
        self.stream_active = true;
    }

    pub fn feed_voiced(&mut self, samples_16k: &[f32], voiced: bool) -> Result<String> {
        if !self.stream_active {
            self.begin_stream();
        }
        if !samples_16k.is_empty() {
            self.pcm.extend_from_slice(samples_16k);
            if voiced {
                self.voiced_samples += samples_16k.len();
            }
            // Cap buffer at 30 seconds @ 16 kHz (~960 KB WAV)
            const MAX_SAMPLES: usize = 480_000;
            if self.pcm.len() > MAX_SAMPLES {
                let excess = self.pcm.len() - MAX_SAMPLES;
                self.pcm.drain(..excess);
            }
        }
        Ok(self.current_text.clone())
    }

    pub fn finalize(&mut self) -> Result<String> {
        if !self.stream_active {
            return Ok(String::new());
        }
        let pcm = std::mem::take(&mut self.pcm);
        let voiced = self.voiced_samples;
        self.reset();

        if voiced < 2_400 || pcm.len() < 4_800 {
            return Ok(String::new());
        }
        self.transcribe_wav(&pcm)
    }

    pub fn reset(&mut self) {
        self.pcm.clear();
        self.voiced_samples = 0;
        self.current_text.clear();
        self.stream_active = false;
    }

    pub fn current_text(&self) -> String {
        self.current_text.clone()
    }

    fn transcribe_wav(&self, samples_16k: &[f32]) -> Result<String> {
        let wav_bytes = encode_wav_i16_mono_16k(samples_16k);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!("buadive_groq_{stamp}.wav"));
        std::fs::write(&tmp_path, &wav_bytes)
            .map_err(|e| anyhow!("failed to write temp WAV for Groq STT: {e}"))?;

        let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
        let file_arg = format!("file=@{}", tmp_path.to_string_lossy());
        let model_arg = format!("model={}", self.model);
        let auth_arg = format!("Authorization: Bearer {}", self.api_key);

        let output = Command::new(curl_bin)
            .args([
                "-sS",
                "--fail",
                "--max-time",
                "15",
                "-H",
                &auth_arg,
                "-F",
                &file_arg,
                "-F",
                &model_arg,
                "-F",
                "response_format=text",
                "https://api.groq.com/openai/v1/audio/transcriptions",
            ])
            .output();

        let _ = std::fs::remove_file(&tmp_path);

        let out = output.map_err(|e| anyhow!("failed to invoke {curl_bin} for Groq STT: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(anyhow!("Groq Whisper API error: {}", err.trim()));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
}

fn encode_wav_i16_mono_16k(samples: &[f32]) -> Vec<u8> {
    let sample_rate: u32 = 16_000;
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let byte_rate: u32 = sample_rate * channels as u32 * (bits_per_sample as u32 / 8);
    let block_align: u16 = channels * (bits_per_sample / 8);
    let data_len: u32 = (samples.len() * 2) as u32;
    let riff_len: u32 = 36 + data_len;

    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_len.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());

    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let pcm_val = (clamped * 32767.0) as i16;
        buf.extend_from_slice(&pcm_val.to_le_bytes());
    }
    buf
}
