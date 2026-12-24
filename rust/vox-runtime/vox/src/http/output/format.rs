//! The audio formats a speech response can be encoded in.

use crate::http::ApiError;

/// A speech `response_format`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::http) enum Format {
    /// MPEG audio layer III.
    Mp3,
    /// 16-bit mono PCM in a WAV container.
    Wav,
    /// Raw 16-bit little-endian mono PCM.
    Pcm,
    /// FLAC.
    Flac,
    /// Opus in an Ogg container.
    Opus,
}

impl Format {
    /// Parses a `response_format`, case-insensitively; none means WAV.
    pub(in crate::http) fn parse(value: Option<&str>) -> Result<Self, ApiError> {
        match value.unwrap_or_default().to_ascii_lowercase().as_str() {
            "mp3" => Ok(Self::Mp3),
            "" | "wav" => Ok(Self::Wav),
            "pcm" => Ok(Self::Pcm),
            "flac" => Ok(Self::Flac),
            "opus" => Ok(Self::Opus),
            _ => Err(ApiError::invalid(
                "Supported speech formats are wav, pcm, mp3, flac, and opus",
            )),
        }
    }

    /// The response `Content-Type`.
    pub(in crate::http) fn content_type(self) -> &'static str {
        match self {
            Self::Mp3 => "audio/mpeg",
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/L16",
            Self::Flac => "audio/flac",
            Self::Opus => "audio/opus",
        }
    }

    /// The response `Content-Disposition`, naming a `speech.<format>` file.
    pub(in crate::http) fn content_disposition(self) -> &'static str {
        match self {
            Self::Wav => "attachment; filename=speech.wav",
            Self::Pcm => "attachment; filename=speech.pcm",
            Self::Mp3 => "attachment; filename=speech.mp3",
            Self::Flac => "attachment; filename=speech.flac",
            Self::Opus => "attachment; filename=speech.opus",
        }
    }

    /// Whether audio can be sent as it is produced; other formats are
    /// encoded completely before the body starts.
    pub(super) fn incremental(self) -> bool {
        matches!(self, Self::Wav | Self::Pcm | Self::Mp3)
    }
}
