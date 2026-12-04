use std::path::Path;
use std::process::Command;

use crate::error::CaptionError;

#[derive(Debug, Clone, PartialEq)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

pub fn probe_video(input: &Path, ffmpeg_path: &Path) -> Result<VideoInfo, CaptionError> {
    let ffprobe_name = if cfg!(target_os = "windows") {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };

    let ffprobe_path = ffmpeg_path
        .parent()
        .map(|dir| dir.join(ffprobe_name))
        .unwrap_or_else(|| Path::new(ffprobe_name).to_path_buf());

    if ffprobe_path.exists() {
        let result = Command::new(&ffprobe_path)
            .args([
                "-v",
                "quiet",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate:stream_side_data=rotation",
                "-of",
                "csv=p=0",
                &input.to_string_lossy(),
            ])
            .output();

        if let Ok(output) = result {
            if output.status.success() {
                let csv = String::from_utf8_lossy(&output.stdout);
                if let Ok(info) = parse_ffprobe_csv(csv.trim()) {
                    return Ok(info);
                }
            }
        }
    }

    let output = Command::new(ffmpeg_path)
        .args(["-i", &input.to_string_lossy()])
        .output()
        .map_err(|e| CaptionError::VideoProbeError(format!("Failed to run ffmpeg: {}", e)))?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_ffmpeg_stderr(&stderr)
}

// FFmpeg autorotates on decode, so the burn pipeline must size its overlay to the
// displayed frame, not the coded one.
fn display_dims(width: u32, height: u32, rotation: f64) -> (u32, u32) {
    let quarter_turns = (rotation / 90.0).round() as i64;
    if quarter_turns.rem_euclid(2) == 1 {
        (height, width)
    } else {
        (width, height)
    }
}

// Expected format: `width,height,r_frame_rate[,rotation]` e.g. `1920,1080,30/1,-90`
pub fn parse_ffprobe_csv(csv: &str) -> Result<VideoInfo, CaptionError> {
    let line = csv.lines().find(|l| !l.trim().is_empty()).unwrap_or(csv);

    let parts: Vec<&str> = line.split(',').collect();
    if parts.len() < 3 {
        return Err(CaptionError::VideoProbeError(format!(
            "ffprobe CSV has too few fields (expected 3, got {}): {:?}",
            parts.len(),
            csv
        )));
    }

    let width = parts[0].trim().parse::<u32>().map_err(|_| {
        CaptionError::VideoProbeError(format!("Invalid width in ffprobe CSV: {:?}", parts[0]))
    })?;

    let height = parts[1].trim().parse::<u32>().map_err(|_| {
        CaptionError::VideoProbeError(format!("Invalid height in ffprobe CSV: {:?}", parts[1]))
    })?;

    let fps = parse_frame_rate(parts[2].trim())?;

    let rotation = match parts.get(3).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(r) => r.parse::<f64>().map_err(|_| {
            CaptionError::VideoProbeError(format!("Invalid rotation in ffprobe CSV: {:?}", r))
        })?,
        None => 0.0,
    };
    let (width, height) = display_dims(width, height, rotation);

    Ok(VideoInfo { width, height, fps })
}

// Handles fractional notation (`30/1`, `30000/1001`) and decimal notation (`29.97`).
pub fn parse_frame_rate(s: &str) -> Result<f64, CaptionError> {
    if let Some((num_str, den_str)) = s.split_once('/') {
        let num = num_str.trim().parse::<f64>().map_err(|_| {
            CaptionError::VideoProbeError(format!("Invalid frame rate numerator: {:?}", num_str))
        })?;
        let den = den_str.trim().parse::<f64>().map_err(|_| {
            CaptionError::VideoProbeError(format!("Invalid frame rate denominator: {:?}", den_str))
        })?;
        if den == 0.0 {
            return Err(CaptionError::VideoProbeError(format!(
                "Frame rate denominator is zero: {:?}",
                s
            )));
        }
        Ok(num / den)
    } else {
        s.trim()
            .parse::<f64>()
            .map_err(|_| CaptionError::VideoProbeError(format!("Invalid frame rate: {:?}", s)))
    }
}

// Reads `rotation of -90.00 degrees` from the side-data lines that follow a stream line.
fn stream_rotation<'a>(following: impl Iterator<Item = &'a str>) -> f64 {
    following
        .take_while(|l| !l.contains("Stream #"))
        .find_map(|l| {
            let rest = l.split_once("rotation of")?.1;
            rest.split_whitespace().next()?.parse::<f64>().ok()
        })
        .unwrap_or(0.0)
}

pub fn parse_ffmpeg_stderr(stderr: &str) -> Result<VideoInfo, CaptionError> {
    let lines: Vec<&str> = stderr.lines().collect();
    for (idx, &line) in lines.iter().enumerate() {
        if !line.contains("Video:") {
            continue;
        }

        let dims = line.split(',').find_map(|segment| {
            let segment = segment.trim();
            segment.split_whitespace().find_map(|token| {
                let token = token.trim_end_matches(|c: char| !c.is_ascii_digit());
                let (w_str, h_str) = token.split_once('x')?;
                let width = w_str.parse::<u32>().ok()?;
                let height = h_str.parse::<u32>().ok()?;
                if width == 0 || height == 0 {
                    return None;
                }
                Some((width, height))
            })
        });

        let (width, height) = match dims {
            Some(d) => d,
            None => continue,
        };

        let fps = line.split(',').find_map(|segment| {
            let segment = segment.trim();
            let tokens: Vec<&str> = segment.split_whitespace().collect();
            for i in 0..tokens.len().saturating_sub(1) {
                if tokens[i + 1] == "fps" {
                    return parse_frame_rate(tokens[i]).ok();
                }
            }
            None
        });

        let fps = match fps {
            Some(f) => f,
            None => continue,
        };

        let rotation = stream_rotation(lines[idx + 1..].iter().copied());
        let (width, height) = display_dims(width, height, rotation);

        return Ok(VideoInfo { width, height, fps });
    }

    Err(CaptionError::VideoProbeError(
        "No video stream found in ffmpeg output".to_string(),
    ))
}

// ---

#[cfg(test)]
mod tests {
    use super::*;

    // ── parse_ffprobe_csv ────────────────────────────────────────────────────

    #[test]
    fn parse_ffprobe_csv_standard() {
        let info = parse_ffprobe_csv("1080,1920,30/1").unwrap();
        assert_eq!(info.width, 1080);
        assert_eq!(info.height, 1920);
        assert_eq!(info.fps, 30.0);
    }

    #[test]
    fn parse_ffprobe_csv_ntsc() {
        let info = parse_ffprobe_csv("1920,1080,30000/1001").unwrap();
        assert_eq!(info.width, 1920);
        assert_eq!(info.height, 1080);
        assert!((info.fps - 29.97002997).abs() < 0.001);
    }

    #[test]
    fn parse_ffprobe_csv_too_few_fields() {
        let err = parse_ffprobe_csv("1080,1920").unwrap_err();
        assert!(matches!(err, CaptionError::VideoProbeError(_)));
        assert!(err.to_string().contains("too few fields"));
    }

    // ── parse_frame_rate ────────────────────────────────────────────────────

    #[test]
    fn parse_frame_rate_fraction() {
        assert_eq!(parse_frame_rate("30/1").unwrap(), 30.0);
        let fps = parse_frame_rate("24000/1001").unwrap();
        assert!((fps - 23.976).abs() < 0.001);
    }

    #[test]
    fn parse_frame_rate_decimal() {
        assert_eq!(parse_frame_rate("29.97").unwrap(), 29.97);
    }

    #[test]
    fn parse_frame_rate_zero_denominator() {
        let err = parse_frame_rate("30/0").unwrap_err();
        assert!(matches!(err, CaptionError::VideoProbeError(_)));
        assert!(err.to_string().contains("zero"));
    }

    // ── parse_ffmpeg_stderr ──────────────────────────────────────────────────

    #[test]
    fn parse_ffmpeg_stderr_finds_video_stream() {
        let stderr = r#"ffmpeg version 6.1.1
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'test.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:01:23.45, start: 0.000000, bitrate: 5000 kb/s
  Stream #0:0(und): Video: h264 (High), yuv420p, 1080x1920 [SAR 1:1 DAR 9:16], 4900 kb/s, 30 fps, 30 tbr, 90k tbn, 60 tbc
  Stream #0:1(und): Audio: aac, 44100 Hz, stereo, fltp, 128 kb/s
"#;
        let info = parse_ffmpeg_stderr(stderr).unwrap();
        assert_eq!(info.width, 1080);
        assert_eq!(info.height, 1920);
        assert_eq!(info.fps, 30.0);
    }

    #[test]
    fn parse_ffmpeg_stderr_no_video() {
        let stderr = r#"ffmpeg version 6.1.1
Input #0, mp3, from 'audio.mp3':
  Stream #0:0: Audio: mp3, 44100 Hz, stereo, fltp, 192 kb/s
"#;
        let err = parse_ffmpeg_stderr(stderr).unwrap_err();
        assert!(matches!(err, CaptionError::VideoProbeError(_)));
        assert!(err.to_string().contains("No video stream"));
    }

    #[test]
    fn parse_ffmpeg_stderr_decimal_fps() {
        let stderr = r#"ffmpeg version 6.1.1
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'test.mp4':
  Stream #0:0(und): Video: h264, yuv420p, 1920x1080, 4900 kb/s, 29.97 fps, 29.97 tbr, 90k tbn
"#;
        let info = parse_ffmpeg_stderr(stderr).unwrap();
        assert_eq!(info.width, 1920);
        assert_eq!(info.height, 1080);
        assert_eq!(info.fps, 29.97);
    }

    // ── rotation ─────────────────────────────────────────────────────────────

    #[test]
    fn display_dims_swaps_on_quarter_turns() {
        for r in [90.0, -90.0, 270.0, -270.0, 89.99] {
            assert_eq!(display_dims(1920, 1080, r), (1080, 1920), "rotation {r}");
        }
    }

    #[test]
    fn display_dims_keeps_on_half_turns() {
        for r in [0.0, 180.0, -180.0, 360.0] {
            assert_eq!(display_dims(1920, 1080, r), (1920, 1080), "rotation {r}");
        }
    }

    #[test]
    fn parse_ffprobe_csv_rotated_swaps_dims() {
        let info = parse_ffprobe_csv("1920,1080,30/1,-90").unwrap();
        assert_eq!((info.width, info.height), (1080, 1920));
        assert_eq!(info.fps, 30.0);
    }

    #[test]
    fn parse_ffprobe_csv_upside_down_keeps_dims() {
        let info = parse_ffprobe_csv("1920,1080,30/1,180").unwrap();
        assert_eq!((info.width, info.height), (1920, 1080));
    }

    #[test]
    fn parse_ffprobe_csv_empty_rotation_field_is_unrotated() {
        let info = parse_ffprobe_csv("1920,1080,30/1,").unwrap();
        assert_eq!((info.width, info.height), (1920, 1080));
    }

    #[test]
    fn parse_ffprobe_csv_invalid_rotation_errors() {
        let err = parse_ffprobe_csv("1920,1080,30/1,abc").unwrap_err();
        assert!(err.to_string().contains("Invalid rotation"));
    }

    #[test]
    fn parse_ffmpeg_stderr_rotated_swaps_dims() {
        let stderr = r#"Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'IMG_5200.mp4':
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 1920x1080, 4543 kb/s, 28.93 fps, 30 tbr, 15360 tbn (default)
    Metadata:
      handler_name    : Core Media Video
    Side data:
      Display Matrix: rotation of -90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC), 48000 Hz, stereo, fltp, 194 kb/s (default)
"#;
        let info = parse_ffmpeg_stderr(stderr).unwrap();
        assert_eq!((info.width, info.height), (1080, 1920));
        assert_eq!(info.fps, 28.93);
    }

    #[test]
    fn parse_ffmpeg_stderr_older_displaymatrix_format() {
        let stderr = r#"  Stream #0:0(und): Video: h264 (High), yuv420p, 1920x1080, 4900 kb/s, 30 fps, 30 tbr, 90k tbn
    Side data:
      displaymatrix: rotation of 90.00 degrees
"#;
        let info = parse_ffmpeg_stderr(stderr).unwrap();
        assert_eq!((info.width, info.height), (1080, 1920));
    }

    #[test]
    fn parse_ffmpeg_stderr_ignores_rotation_of_later_stream() {
        let stderr = r#"  Stream #0:0(und): Video: h264, yuv420p, 1920x1080, 4900 kb/s, 30 fps, 30 tbr, 90k tbn
  Stream #0:1(und): Video: mjpeg, yuvj420p, 320x240, 90k tbr, 90k tbn
    Side data:
      Display Matrix: rotation of -90.00 degrees
"#;
        let info = parse_ffmpeg_stderr(stderr).unwrap();
        assert_eq!((info.width, info.height), (1920, 1080));
    }
}
