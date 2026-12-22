use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use casier_core::extract::archive::{MAX_ARCHIVE_ENTRY_NAME_LEN, list_archive_entries};
use casier_core::extract::ocr::run_tesseract_ocr;
use casier_core::extract::pdf::{extract_pdf_text, render_pdf_cover};
use casier_core::extract::subprocess::{SubprocessError, run_bounded_command};
use casier_core::extract::thumb::{
    DEFAULT_THUMB_MAX_EDGE, apply_exif_orientation_code, compute_phash_hex, encode_webp_preview,
    load_bounded_image, phash_hamming_distance, prepare_siglip_image_tensor, write_webp_thumbnail,
};
use casier_core::extract::video::{extract_video_keyframes, probe_video_duration_secs};
use casier_core::extract::{CpuExtractor, DEFAULT_MAX_CONCURRENT_JOBS};
use casier_protocol::config::CasierConfig;
use flate2::Compression;
use flate2::write::GzEncoder;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use tempfile::tempdir;

fn make_pattern_image_a(width: u32, height: u32) -> DynamicImage {
    let mut img = RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = if x < width / 2 { 235 } else { 20 };
        let g = if y < height / 2 { 210 } else { 30 };
        let b = u8::try_from((x + y) % 256).unwrap_or(0);
        *px = Rgb([r, g, b]);
    }
    DynamicImage::ImageRgb8(img)
}

fn make_pattern_image_b(width: u32, height: u32) -> DynamicImage {
    let mut img = RgbImage::new(width, height);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let checker = ((x / 8) + (y / 8)) % 2 == 0;
        let r = if checker { 15 } else { 245 };
        let g = if x > y { 240 } else { 10 };
        let b = if y > height / 3 { 220 } else { 40 };
        *px = Rgb([r, g, b]);
    }
    DynamicImage::ImageRgb8(img)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffff_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap();
    out.extend_from_slice(&len.to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn build_oversized_png_header(width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IEND", &[]);
    out
}

/// Builds a minimal valid ZIP archive containing only stored entries with
/// arbitrary payload bytes (allows asserting reader inspects headers only).
fn write_minimal_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let mut out = Vec::new();
    let mut cd = Vec::new();

    for &(name, data) in entries {
        let local_offset = u32::try_from(out.len()).unwrap();
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).unwrap();
        let crc = crc32_ieee(data);
        let size = u32::try_from(data.len()).unwrap();

        // Local file header.
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&0_u16.to_le_bytes()); // method = store
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header.
        cd.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        cd.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        cd.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        cd.extend_from_slice(&0_u16.to_le_bytes()); // flags
        cd.extend_from_slice(&0_u16.to_le_bytes()); // method
        cd.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        cd.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&size.to_le_bytes());
        cd.extend_from_slice(&name_len.to_le_bytes());
        cd.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        cd.extend_from_slice(&0_u16.to_le_bytes()); // comment len
        cd.extend_from_slice(&0_u16.to_le_bytes()); // disk start
        cd.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        cd.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        cd.extend_from_slice(&local_offset.to_le_bytes());
        cd.extend_from_slice(name_bytes);
    }

    let cd_offset = u32::try_from(out.len()).unwrap();
    let cd_size = u32::try_from(cd.len()).unwrap();
    let entry_count = u16::try_from(entries.len()).unwrap();
    out.extend_from_slice(&cd);

    // End of central directory.
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0_u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // comment len

    std::fs::write(path, out).unwrap();
}

/// Builds a minimal valid 1-page PDF 1.4 with crisp Helvetica text.
fn build_synthetic_pdf(text: &str) -> Vec<u8> {
    let stream = format!("BT\n/F1 28 Tf\n72 700 Td\n({text}) Tj\nET\n");
    let obj1 = "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_owned();
    let obj2 = "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_owned();
    let obj3 = "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n".to_owned();
    let obj4 = format!(
        "4 0 obj\n<< /Length {} >>\nstream\n{stream}endstream\nendobj\n",
        stream.len()
    );
    let obj5 =
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_owned();

    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::with_capacity(5);
    for obj in [&obj1, &obj2, &obj3, &obj4, &obj5] {
        offsets.push(pdf.len());
        pdf.extend_from_slice(obj.as_bytes());
    }
    let xref_offset = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for offset in offsets {
        let entry = format!("{offset:010} 00000 n \n");
        pdf.extend_from_slice(entry.as_bytes());
    }
    let trailer = format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n");
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}

fn tool_in_path(name: &str) -> bool {
    std::process::Command::new(name)
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
        || std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
}

#[test]
fn webp_thumbnail_atomic_idempotent_and_phash_separates_images() {
    let dir = tempdir().unwrap();
    let cache_dir = dir.path().join("cache");
    let blake3 = "ab12cd34ef567890ab12cd34ef567890ab12cd34ef567890ab12cd34ef567890";

    let img_a = make_pattern_image_a(800, 600);
    let img_b = make_pattern_image_b(800, 600);

    let key1 = write_webp_thumbnail(&cache_dir, blake3, &img_a, DEFAULT_THUMB_MAX_EDGE).unwrap();
    let key2 = write_webp_thumbnail(&cache_dir, blake3, &img_a, DEFAULT_THUMB_MAX_EDGE).unwrap();
    assert_eq!(key1, format!("ab/{blake3}.webp"));
    assert_eq!(key1, key2);

    let thumb_path = cache_dir.join("thumbs").join(&key1);
    let decoded = load_bounded_image(&thumb_path).unwrap();
    assert!(decoded.width() <= DEFAULT_THUMB_MAX_EDGE);
    assert!(decoded.height() <= DEFAULT_THUMB_MAX_EDGE);

    let hash_a1 = compute_phash_hex(&img_a);
    let hash_a2 = compute_phash_hex(&img_a.resize(256, 192, image::imageops::FilterType::Triangle));
    let hash_b = compute_phash_hex(&img_b);

    assert_eq!(hash_a1.len(), 16);
    assert_eq!(phash_hamming_distance(&hash_a1, &hash_a1), Some(0));
    assert!(phash_hamming_distance(&hash_a1, &hash_a2).unwrap() <= 4);
    assert!(phash_hamming_distance(&hash_a1, &hash_b).unwrap() > 10);
    assert_eq!(phash_hamming_distance("invalid", &hash_a1), None);

    // Reject path traversal in blake3 key.
    assert!(write_webp_thumbnail(&cache_dir, "../escape", &img_a, 256).is_err());
}

#[test]
fn prepare_siglip_image_tensor_matches_expected_range_and_layout() {
    let black = DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 16, Rgb([0, 0, 0])));
    let white = DynamicImage::ImageRgb8(RgbImage::from_pixel(16, 32, Rgb([255, 255, 255])));
    let mid = DynamicImage::ImageRgb8(RgbImage::from_pixel(256, 256, Rgb([128, 128, 128])));

    let t_black = prepare_siglip_image_tensor(&black);
    let t_white = prepare_siglip_image_tensor(&white);
    let t_mid = prepare_siglip_image_tensor(&mid);

    let expected_len = 3 * 256 * 256;
    assert_eq!(t_black.len(), expected_len);
    assert_eq!(t_white.len(), expected_len);
    assert_eq!(t_mid.len(), expected_len);

    assert!((t_black[0] - (-1.0)).abs() < 1e-6);
    assert!((t_black[expected_len - 1] - (-1.0)).abs() < 1e-6);
    assert!((t_white[0] - 1.0).abs() < 1e-6);
    assert!((t_white[expected_len - 1] - 1.0).abs() < 1e-6);
    assert!((t_mid[0] - ((128.0_f32 / 255.0 - 0.5) / 0.5)).abs() < 1e-5);
    assert!((t_mid[0] - 0.003_921_569).abs() < 1e-5);
}

#[test]
fn load_bounded_image_rejects_oversized_header() {
    let dir = tempdir().unwrap();
    let bomb = dir.path().join("bomb.png");
    std::fs::write(&bomb, build_oversized_png_header(20_000, 20_000)).unwrap();

    let err = load_bounded_image(&bomb).unwrap_err();
    let msg = err.to_string().to_ascii_lowercase();
    assert!(
        msg.contains("limit")
            || msg.contains("dimension")
            || msg.contains("width")
            || msg.contains("decode"),
        "unexpected error for oversized PNG header: {err}"
    );
}

#[test]
fn archive_listing_reads_headers_only_and_enforces_caps_and_sanitization() {
    let dir = tempdir().unwrap();
    let zip_path = dir.path().join("sample.zip");
    let long_name = format!("{}.txt", "x".repeat(320));
    let zip_entries = vec![
        ("docs/readme.md", b"ignored payload".as_slice()),
        ("bad\x07name.txt", b"control char".as_slice()),
        (long_name.as_str(), b"long".as_slice()),
        ("extra1.bin", b"one".as_slice()),
        ("extra2.bin", b"two".as_slice()),
    ];
    write_minimal_zip(&zip_path, &zip_entries);

    let listed = list_archive_entries(&zip_path, 2).unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0], "docs/readme.md");
    assert_eq!(listed[1].len(), MAX_ARCHIVE_ENTRY_NAME_LEN);

    // tar.gz with 10 entries capped at 4.
    let tgz_path = dir.path().join("sample.tar.gz");
    {
        let file = File::create(&tgz_path).unwrap();
        let encoder = GzEncoder::new(file, Compression::default());
        let mut builder = tar::Builder::new(encoder);
        for i in 0..10 {
            let payload = format!("payload-{i}");
            let mut header = tar::Header::new_gnu();
            header.set_size(u64::try_from(payload.len()).unwrap());
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(
                    &mut header,
                    format!("folder/file_{i}.txt"),
                    payload.as_bytes(),
                )
                .unwrap();
        }
        let encoder = builder.into_inner().unwrap();
        let mut file = encoder.finish().unwrap();
        file.flush().unwrap();
    }

    let tar_listed = list_archive_entries(&tgz_path, 4).unwrap();
    assert_eq!(
        tar_listed,
        vec![
            "folder/file_0.txt",
            "folder/file_1.txt",
            "folder/file_2.txt",
            "folder/file_3.txt",
        ]
    );
}

#[tokio::test]
async fn subprocess_enforces_timeout_byte_caps_and_not_found() {
    let start = Instant::now();
    let err = run_bounded_command(
        "sh",
        ["-c", "sleep 30"],
        Duration::from_millis(250),
        1024,
        1024,
    )
    .await
    .unwrap_err();
    let elapsed = start.elapsed();
    assert!(matches!(err, SubprocessError::Timeout { .. }));
    assert!(
        elapsed < Duration::from_secs(2),
        "timeout kill took too long: {elapsed:?}"
    );

    let cap_err = run_bounded_command(
        "sh",
        [
            "-c",
            "i=0; while [ $i -lt 200 ]; do printf '0123456789'; i=$((i+1)); done",
        ],
        Duration::from_secs(5),
        128,
        1024,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        cap_err,
        SubprocessError::OutputLimitExceeded {
            stream: "stdout",
            max_bytes: 128,
            ..
        }
    ));

    let missing = run_bounded_command(
        "casier-nonexistent-binary-xyz-999",
        ["--version"],
        Duration::from_secs(2),
        1024,
        1024,
    )
    .await
    .unwrap_err();
    assert!(matches!(missing, SubprocessError::NotFound { .. }));
}

#[tokio::test]
async fn ocr_rejects_invalid_language_tokens() {
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, Rgb([255, 255, 255])));
    for bad in [
        vec!["eng+por".to_owned()],
        vec!["../evil".to_owned()],
        vec!["ENG".to_owned()],
        vec![String::new()],
        Vec::new(),
    ] {
        assert!(
            run_tesseract_ocr(&img, &bad, 512, Duration::from_secs(5), 4096)
                .await
                .is_err(),
            "expected invalid language rejection for {bad:?}"
        );
    }
}

#[tokio::test]
async fn cpu_extractor_processes_png_and_enforces_config() {
    let dir = tempdir().unwrap();
    let png_path = dir.path().join("sample.png");
    let img = make_pattern_image_a(320, 240);
    img.save_with_format(&png_path, ImageFormat::Png).unwrap();

    let mut cfg = CasierConfig::default();
    cfg.paths.cache_dir = dir.path().join("cache");
    let extractor = CpuExtractor::new(DEFAULT_MAX_CONCURRENT_JOBS);
    assert_eq!(extractor.max_concurrent_jobs(), 2);

    let blake3 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let content = extractor
        .extract_file(&png_path, blake3, "image/png", "png", &cfg)
        .await
        .unwrap();

    assert_eq!(content.width, Some(320));
    assert_eq!(content.height, Some(240));
    assert_eq!(content.visual_images.len(), 1);
    assert_eq!(content.phash.as_deref().map(str::len), Some(16));
    let expected_key = format!("01/{blake3}.webp");
    assert_eq!(content.thumb_key.as_deref(), Some(expected_key.as_str()));
    assert!(
        cfg.paths
            .cache_dir
            .join("thumbs")
            .join(content.thumb_key.unwrap())
            .is_file()
    );
}

#[tokio::test]
async fn pdf_video_and_tesseract_smoke_tests() {
    let dir = tempdir().unwrap();

    if tool_in_path("pdftotext") && tool_in_path("pdftoppm") {
        let pdf_path = dir.path().join("smoke.pdf");
        std::fs::write(&pdf_path, build_synthetic_pdf("CASIER OCR TEST 12345")).unwrap();

        let text = extract_pdf_text(&pdf_path, 2, 65_536, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(
            text.contains("CASIER") && text.contains("12345"),
            "unexpected pdftotext output: {text:?}"
        );

        let cover = render_pdf_cover(&pdf_path, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(cover.width() > 0 && cover.width() <= DEFAULT_THUMB_MAX_EDGE);
        assert!(cover.height() > 0 && cover.height() <= DEFAULT_THUMB_MAX_EDGE);

        if tool_in_path("tesseract") {
            let langs = vec!["eng".to_owned(), "por".to_owned()];
            let ocr = run_tesseract_ocr(&cover, &langs, 1024, Duration::from_secs(15), 32_768)
                .await
                .unwrap();
            let ocr_text = ocr.unwrap_or_default();
            assert!(
                ocr_text.contains("CASIER") || ocr_text.contains("TEST"),
                "unexpected tesseract OCR output: {ocr_text:?}"
            );
        }
    }

    if tool_in_path("ffmpeg") && tool_in_path("ffprobe") {
        let mp4_path = dir.path().join("smoke.mp4");
        let generated = run_bounded_command(
            "ffmpeg",
            [
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=2.5:size=160x120:rate=10",
                "-c:v",
                "mpeg4",
                "-pix_fmt",
                "yuv420p",
                mp4_path.to_str().unwrap(),
            ],
            Duration::from_secs(15),
            4096,
            16_384,
        )
        .await;
        if generated.is_ok() {
            let duration = probe_video_duration_secs(&mp4_path, Duration::from_secs(10))
                .await
                .unwrap();
            assert!(duration.is_some_and(|d| (2.0..=3.5).contains(&d)));

            let frames = extract_video_keyframes(&mp4_path, Duration::from_secs(15))
                .await
                .unwrap();
            assert_eq!(frames.len(), 3);
            for frame in frames {
                assert!(frame.width() > 0 && frame.width() <= DEFAULT_THUMB_MAX_EDGE);
                assert!(frame.height() > 0 && frame.height() <= DEFAULT_THUMB_MAX_EDGE);
            }
        }
    }
}

/// Inserts a minimal EXIF APP1 segment with Big-Endian TIFF Orientation=`orientation` right
/// after JPEG SOI (`FF D8`).
fn inject_jpeg_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    assert!(jpeg.len() >= 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    // EXIF header (6) + TIFF header (8) + IFD count (2) + 1 entry (12) + next IFD (4) = 32 bytes
    let mut app1 = Vec::with_capacity(36);
    app1.extend_from_slice(&[0xFF, 0xE1]);
    let seg_len: u16 = 2 + 6 + 8 + 2 + 12 + 4;
    app1.extend_from_slice(&seg_len.to_be_bytes());
    app1.extend_from_slice(b"Exif\0\0");
    // Big-endian TIFF header ("MM", 42, IFD0 offset = 8)
    app1.extend_from_slice(b"MM\x00\x2A\x00\x00\x00\x08");
    // IFD0: 1 entry (tag 0x0112 Orientation, type 3 SHORT, count 1, value = orientation)
    app1.extend_from_slice(&1_u16.to_be_bytes());
    app1.extend_from_slice(&0x0112_u16.to_be_bytes());
    app1.extend_from_slice(&3_u16.to_be_bytes());
    app1.extend_from_slice(&1_u32.to_be_bytes());
    app1.extend_from_slice(&orientation.to_be_bytes());
    app1.extend_from_slice(&0_u16.to_be_bytes());
    // Next IFD offset = 0
    app1.extend_from_slice(&0_u32.to_be_bytes());

    let mut out = Vec::with_capacity(jpeg.len() + app1.len());
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[test]
fn load_bounded_image_applies_exif_orientation_and_encodes_preview() {
    let dir = tempdir().unwrap();

    // 1) Create a 120x60 landscape JPEG with red left edge, tagged EXIF Orientation=6 (90° CW).
    let mut raw = RgbImage::new(120, 60);
    for (x, _y, px) in raw.enumerate_pixels_mut() {
        *px = if x < 20 {
            Rgb([240, 10, 10])
        } else {
            Rgb([15, 20, 220])
        };
    }
    let mut jpeg_buf = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(raw)
        .write_to(&mut jpeg_buf, ImageFormat::Jpeg)
        .unwrap();
    let oriented_jpeg = inject_jpeg_exif_orientation(&jpeg_buf.into_inner(), 6);
    let path = dir.path().join("portrait_exif6.jpg");
    std::fs::write(&path, &oriented_jpeg).unwrap();

    // Decoding via `load_bounded_image` must rotate 120x60 -> 60x120 portrait, with red at TOP!
    let decoded = load_bounded_image(&path).expect("decode exif6 jpeg");
    assert_eq!(decoded.width(), 60, "EXIF 6 must swap landscape to portrait width");
    assert_eq!(decoded.height(), 120, "EXIF 6 must swap landscape to portrait height");
    let top_px = decoded.to_rgb8().get_pixel(30, 5).0;
    let bot_px = decoded.to_rgb8().get_pixel(30, 110).0;
    assert!(top_px[0] > 180 && top_px[2] < 80, "top should be red, got {top_px:?}");
    assert!(bot_px[2] > 160 && bot_px[0] < 80, "bottom should be blue, got {bot_px:?}");

    // 2) Verify tags 2..=8 transform dimensions as expected via `apply_exif_orientation_code`.
    for code in 2..=8_u16 {
        let mut sample = DynamicImage::ImageRgb8(RgbImage::new(40, 20));
        apply_exif_orientation_code(&mut sample, code);
        if matches!(code, 5..=8) {
            assert_eq!((sample.width(), sample.height()), (20, 40), "tag {code}");
        } else {
            assert_eq!((sample.width(), sample.height()), (40, 20), "tag {code}");
        }
    }

    // 3) High-res WebP preview respects max_edge cap.
    let big = DynamicImage::ImageRgb8(RgbImage::new(2400, 1200));
    let preview_bytes = encode_webp_preview(&big, 1600).expect("encode preview");
    let decoded_preview = image::load_from_memory(&preview_bytes).expect("decode preview webp");
    assert_eq!(decoded_preview.width(), 1600);
    assert_eq!(decoded_preview.height(), 800);
}
