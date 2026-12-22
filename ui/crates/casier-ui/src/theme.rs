//! Swiss Brutalism + Archival Brass design tokens for `casier-ui`.
//!
//! Single source of truth is `design/tokens.json`, verified strictly by unit tests.

use gpui::{FontFeatures, Hsla, Pixels, px, rgb, rgba};

/// Canonical hex color tokens locked to `design/tokens.json`.
#[allow(clippy::unreadable_literal)]
pub mod hex {
    /// Canvas background (`#09090B`).
    pub const SURFACE_CANVAS: u32 = 0x09090B;
    /// Top chrome / header surface (`#0D0D10`).
    pub const SURFACE_CHROME: u32 = 0x0D0D10;
    /// Navigation rail surface (`#111114`).
    pub const SURFACE_RAIL: u32 = 0x111114;
    /// Card surface (`#16161A`).
    pub const SURFACE_CARD: u32 = 0x16161A;
    /// Elevated popover/modal surface (`#1C1C22`).
    pub const SURFACE_ELEVATED: u32 = 0x1C1C22;
    /// Interactive hover surface (`#1E1E24`).
    pub const SURFACE_HOVER: u32 = 0x1E1E24;

    /// Structural 1px hairline border (`#222228`).
    pub const BORDER_HAIRLINE: u32 = 0x222228;
    /// Stronger structural divider (`#32323B`).
    pub const BORDER_STRONG: u32 = 0x32323B;
    /// Keyboard focus outline (`#3F3F46`).
    pub const BORDER_FOCUS: u32 = 0x3F3F46;
    /// Surgical archival brass border accent (`#F59E0B`).
    pub const BORDER_ACCENT: u32 = 0xF59E0B;

    /// Primary foreground text (`#F4F4F5`).
    pub const TEXT_PRIMARY: u32 = 0xF4F4F5;
    /// Secondary metadata text (`#A1A1AA`).
    pub const TEXT_SECONDARY: u32 = 0xA1A1AA;
    /// Muted caption/hint text (`#71717A`).
    pub const TEXT_MUTED: u32 = 0x71717A;
    /// Inverse text on brass fill (`#09090B`).
    pub const TEXT_INVERSE: u32 = 0x09090B;

    /// Archival brass accent (`#F59E0B`).
    pub const ACCENT_BRASS: u32 = 0xF59E0B;
    /// Archival brass hover (`#FBBF24`).
    pub const ACCENT_BRASS_HOVER: u32 = 0xFBBF24;
    /// Archival brass 12% alpha fill (`rgba(245, 158, 11, 0.12)`).
    pub const ACCENT_BRASS_SUBTLE_RGBA: u32 = 0xF59E_0B1F;

    /// Status OK / GPU idle (`#10B981`).
    pub const STATUS_OK: u32 = 0x10B981;
    /// Status busy / VLM active / cooling (`#F59E0B`).
    pub const STATUS_BUSY: u32 = 0xF59E0B;
    /// Status error / conflict (`#EF4444`).
    pub const STATUS_ERROR: u32 = 0xEF4444;
}

/// Primary sans-serif font family name.
pub const FONT_SANS: &str = "Inter";
/// Primary monospace font family name.
pub const FONT_MONO: &str = "JetBrains Mono";

/// Typography scale in pixels (matching `design/tokens.json`).
pub mod font_size {
    /// Extra-small badge/telemetry text (`11px`).
    pub const XS: f32 = 11.0;
    /// Small metadata text (`12px`).
    pub const SM: f32 = 12.0;
    /// Base UI body text (`13px`).
    pub const BASE: f32 = 13.0;
    /// Medium section title (`14px`).
    pub const MD: f32 = 14.0;
    /// Large title (`16px`).
    pub const LG: f32 = 16.0;
    /// Extra-large heading (`20px`).
    pub const XL: f32 = 20.0;
    /// Display metric (`28px`).
    pub const XXL: f32 = 28.0;
}

/// Strict dry corner radii (no `rounded_full` pills permitted).
pub mod radius {
    /// Square edge (`0px`).
    pub const NONE: f32 = 0.0;
    /// Micro control/badge/chip radius (`3px`).
    pub const CONTROL: f32 = 3.0;
    /// Panel/card container radius (`4px`).
    pub const PANEL: f32 = 4.0;
}

/// Layout dimensions matching `design/tokens.json`.
pub mod layout {
    /// Left navigation rail width (`220px`).
    pub const RAIL_WIDTH: f32 = 220.0;
    /// Topbar height (`44px`).
    pub const TOPBAR_HEIGHT: f32 = 44.0;
    /// Collapsible right inspector panel width (`340px`).
    pub const INSPECTOR_WIDTH: f32 = 340.0;
    /// Grid card gutter (`12px`).
    pub const GRID_GAP: f32 = 12.0;
    /// Compact bottom status bar height (`24px`).
    pub const STATUSBAR_HEIGHT: f32 = 24.0;
}

/// Brand 3×3 archival drawer grid geometry (1-based accent cell at row 2, col 3).
pub const BRAND_GRID_ROWS: usize = 3;
/// Brand 3×3 archival drawer grid columns.
pub const BRAND_GRID_COLS: usize = 3;
/// 1-based row index of the archival brass cell.
pub const BRAND_ACCENT_ROW: usize = 2;
/// 1-based column index of the archival brass cell.
pub const BRAND_ACCENT_COL: usize = 3;

/// Resolved GPUI theme palette derived directly from [`hex`].
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub canvas: Hsla,
    pub chrome: Hsla,
    pub rail: Hsla,
    pub card: Hsla,
    pub elevated: Hsla,
    pub hover: Hsla,
    pub border_hairline: Hsla,
    pub border_strong: Hsla,
    pub border_focus: Hsla,
    pub border_accent: Hsla,
    pub text_primary: Hsla,
    pub text_secondary: Hsla,
    pub text_muted: Hsla,
    pub text_inverse: Hsla,
    pub brass: Hsla,
    pub brass_hover: Hsla,
    pub brass_subtle: Hsla,
    pub status_ok: Hsla,
    pub status_busy: Hsla,
    pub status_error: Hsla,
}

impl Default for Theme {
    fn default() -> Self {
        Self::archival_dark()
    }
}

impl Theme {
    /// Canonical Swiss Brutalism + Archival Brass palette.
    pub fn archival_dark() -> Self {
        Self {
            canvas: rgb(hex::SURFACE_CANVAS).into(),
            chrome: rgb(hex::SURFACE_CHROME).into(),
            rail: rgb(hex::SURFACE_RAIL).into(),
            card: rgb(hex::SURFACE_CARD).into(),
            elevated: rgb(hex::SURFACE_ELEVATED).into(),
            hover: rgb(hex::SURFACE_HOVER).into(),
            border_hairline: rgb(hex::BORDER_HAIRLINE).into(),
            border_strong: rgb(hex::BORDER_STRONG).into(),
            border_focus: rgb(hex::BORDER_FOCUS).into(),
            border_accent: rgb(hex::BORDER_ACCENT).into(),
            text_primary: rgb(hex::TEXT_PRIMARY).into(),
            text_secondary: rgb(hex::TEXT_SECONDARY).into(),
            text_muted: rgb(hex::TEXT_MUTED).into(),
            text_inverse: rgb(hex::TEXT_INVERSE).into(),
            brass: rgb(hex::ACCENT_BRASS).into(),
            brass_hover: rgb(hex::ACCENT_BRASS_HOVER).into(),
            brass_subtle: rgba(hex::ACCENT_BRASS_SUBTLE_RGBA).into(),
            status_ok: rgb(hex::STATUS_OK).into(),
            status_busy: rgb(hex::STATUS_BUSY).into(),
            status_error: rgb(hex::STATUS_ERROR).into(),
        }
    }

    /// Standard control/chip/badge corner radius (`3px`).
    pub fn radius_control() -> Pixels {
        px(radius::CONTROL)
    }

    /// Standard panel/card corner radius (`4px`).
    pub fn radius_panel() -> Pixels {
        px(radius::PANEL)
    }
}

/// OpenType `tnum=1` feature enabling `tabular-nums` alignment for counters,
/// scores, file sizes, hashes, and live NVML telemetry.
pub fn tabular_nums() -> FontFeatures {
    FontFeatures(std::sync::Arc::new(vec![("tnum".to_owned(), 1)]))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::Value;

    use super::*;

    fn parse_hex_rgb(raw: &str) -> u32 {
        let stripped = raw
            .strip_prefix('#')
            .unwrap_or_else(|| panic!("expected #RRGGBB, got `{raw}`"));
        assert_eq!(stripped.len(), 6, "expected 6-digit hex, got `{raw}`");
        u32::from_str_radix(stripped, 16)
            .unwrap_or_else(|err| panic!("invalid hex `{raw}`: {err}"))
    }

    fn parse_px(raw: &str) -> f32 {
        let stripped = raw
            .strip_suffix("px")
            .unwrap_or_else(|| panic!("expected `<n>px`, got `{raw}`"));
        stripped
            .parse::<f32>()
            .unwrap_or_else(|err| panic!("invalid px `{raw}`: {err}"))
    }

    #[test]
    fn theme_matches_design_tokens_json_exactly() {
        let tokens_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../design/tokens.json");
        let raw = std::fs::read_to_string(&tokens_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", tokens_path.display()));
        let tokens: Value = serde_json::from_str(&raw).expect("valid design/tokens.json");

        // Brand 3x3 grid
        assert_eq!(tokens["brand"]["grid"]["rows"].as_u64(), Some(BRAND_GRID_ROWS as u64));
        assert_eq!(tokens["brand"]["grid"]["cols"].as_u64(), Some(BRAND_GRID_COLS as u64));
        assert_eq!(
            tokens["brand"]["grid"]["accentCell"]["row"].as_u64(),
            Some(BRAND_ACCENT_ROW as u64)
        );
        assert_eq!(
            tokens["brand"]["grid"]["accentCell"]["col"].as_u64(),
            Some(BRAND_ACCENT_COL as u64)
        );

        // Surfaces
        assert_eq!(parse_hex_rgb(tokens["color"]["surface"]["canvas"].as_str().unwrap()), hex::SURFACE_CANVAS);
        assert_eq!(parse_hex_rgb(tokens["color"]["surface"]["chrome"].as_str().unwrap()), hex::SURFACE_CHROME);
        assert_eq!(parse_hex_rgb(tokens["color"]["surface"]["rail"].as_str().unwrap()), hex::SURFACE_RAIL);
        assert_eq!(parse_hex_rgb(tokens["color"]["surface"]["card"].as_str().unwrap()), hex::SURFACE_CARD);
        assert_eq!(parse_hex_rgb(tokens["color"]["surface"]["elevated"].as_str().unwrap()), hex::SURFACE_ELEVATED);

        // Borders
        assert_eq!(parse_hex_rgb(tokens["color"]["border"]["hairline"].as_str().unwrap()), hex::BORDER_HAIRLINE);
        assert_eq!(parse_hex_rgb(tokens["color"]["border"]["strong"].as_str().unwrap()), hex::BORDER_STRONG);
        assert_eq!(parse_hex_rgb(tokens["color"]["border"]["accent"].as_str().unwrap()), hex::BORDER_ACCENT);

        // Text
        assert_eq!(parse_hex_rgb(tokens["color"]["text"]["primary"].as_str().unwrap()), hex::TEXT_PRIMARY);
        assert_eq!(parse_hex_rgb(tokens["color"]["text"]["secondary"].as_str().unwrap()), hex::TEXT_SECONDARY);
        assert_eq!(parse_hex_rgb(tokens["color"]["text"]["muted"].as_str().unwrap()), hex::TEXT_MUTED);
        assert_eq!(parse_hex_rgb(tokens["color"]["text"]["inverse"].as_str().unwrap()), hex::TEXT_INVERSE);

        // Accent & Status
        assert_eq!(parse_hex_rgb(tokens["color"]["accent"]["brass"].as_str().unwrap()), hex::ACCENT_BRASS);
        assert_eq!(parse_hex_rgb(tokens["color"]["accent"]["brassHover"].as_str().unwrap()), hex::ACCENT_BRASS_HOVER);
        assert_eq!(parse_hex_rgb(tokens["color"]["status"]["ok"].as_str().unwrap()), hex::STATUS_OK);
        assert_eq!(parse_hex_rgb(tokens["color"]["status"]["idle"].as_str().unwrap()), hex::STATUS_OK);
        assert_eq!(parse_hex_rgb(tokens["color"]["status"]["busy"].as_str().unwrap()), hex::STATUS_BUSY);
        assert_eq!(parse_hex_rgb(tokens["color"]["status"]["cooling"].as_str().unwrap()), hex::STATUS_BUSY);
        assert_eq!(parse_hex_rgb(tokens["color"]["status"]["error"].as_str().unwrap()), hex::STATUS_ERROR);

        // Typography
        assert_eq!(tokens["typography"]["fontFamily"]["sans"][0].as_str(), Some(FONT_SANS));
        assert_eq!(tokens["typography"]["fontFamily"]["mono"][0].as_str(), Some(FONT_MONO));
        assert_eq!(tokens["typography"]["numeric"]["tabularNums"].as_bool(), Some(true));
        assert!((parse_px(tokens["typography"]["fontSize"]["xs"].as_str().unwrap()) - font_size::XS).abs() < f32::EPSILON);
        assert!((parse_px(tokens["typography"]["fontSize"]["sm"].as_str().unwrap()) - font_size::SM).abs() < f32::EPSILON);
        assert!((parse_px(tokens["typography"]["fontSize"]["base"].as_str().unwrap()) - font_size::BASE).abs() < f32::EPSILON);
        assert!((parse_px(tokens["typography"]["fontSize"]["md"].as_str().unwrap()) - font_size::MD).abs() < f32::EPSILON);
        assert!((parse_px(tokens["typography"]["fontSize"]["lg"].as_str().unwrap()) - font_size::LG).abs() < f32::EPSILON);
        assert!((parse_px(tokens["typography"]["fontSize"]["xl"].as_str().unwrap()) - font_size::XL).abs() < f32::EPSILON);
        assert!((parse_px(tokens["typography"]["fontSize"]["2xl"].as_str().unwrap()) - font_size::XXL).abs() < f32::EPSILON);

        // Radii & No-pill rule
        assert_eq!(tokens["radius"]["pillAllowed"].as_bool(), Some(false));
        assert!((parse_px(tokens["radius"]["none"].as_str().unwrap()) - radius::NONE).abs() < f32::EPSILON);
        assert!((parse_px(tokens["radius"]["xs"].as_str().unwrap()) - radius::CONTROL).abs() < f32::EPSILON);
        assert!((parse_px(tokens["radius"]["sm"].as_str().unwrap()) - radius::CONTROL).abs() < f32::EPSILON);
        assert!((parse_px(tokens["radius"]["md"].as_str().unwrap()) - radius::PANEL).abs() < f32::EPSILON);

        // Layout
        assert!((parse_px(tokens["layout"]["railWidth"].as_str().unwrap()) - layout::RAIL_WIDTH).abs() < f32::EPSILON);
        assert!((parse_px(tokens["layout"]["topbarHeight"].as_str().unwrap()) - layout::TOPBAR_HEIGHT).abs() < f32::EPSILON);
        assert!((parse_px(tokens["layout"]["inspectorWidth"].as_str().unwrap()) - layout::INSPECTOR_WIDTH).abs() < f32::EPSILON);
        assert!((parse_px(tokens["layout"]["gridGap"].as_str().unwrap()) - layout::GRID_GAP).abs() < f32::EPSILON);
    }
}
