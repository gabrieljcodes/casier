//! UTCP v1.0.0 discovery manual builder for `GET /v1/utcp.json`.

use casier_protocol::config::CasierConfig;
use serde_json::{Value, json};

/// Builds a UTCP v1.0.0 manual describing Casier's deterministic REST endpoints.
#[must_use]
pub fn build_utcp_manual(config: &CasierConfig) -> Value {
    let base_url = base_url_from_config(config);
    let tools = vec![
        http_tool(
            "casier_status",
            "Return daemon health, watcher state, queue counts, and GPU telemetry.",
            "GET",
            &format!("{base_url}/v1/status"),
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        ),
        http_tool(
            "casier_search",
            "Run hybrid FTS + vector RRF search across indexed files, screenshots, notes, and links.",
            "GET",
            &format!("{base_url}/v1/search"),
            json!({
                "type": "object",
                "properties": {
                    "q": { "type": "string", "description": "Search query text." },
                    "mode": { "type": "string", "enum": ["all", "visual", "text", "links"] },
                    "kind": { "type": "string", "enum": ["file", "note", "url", "event"] },
                    "category": { "type": "string" },
                    "tag": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500 }
                },
                "required": ["q"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_list_items",
            "List catalog items by view (recent, review, cooling, pinned, archived, missing, quarantine).",
            "GET",
            &format!("{base_url}/v1/items"),
            json!({
                "type": "object",
                "properties": {
                    "view": { "type": "string" },
                    "kind": { "type": "string" },
                    "category": { "type": "string" },
                    "tag": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 500 }
                },
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_get_item",
            "Fetch full deterministic details for a single item UUID (file paths, OCR, tags, relations, ledger).",
            "GET",
            &format!("{base_url}/v1/items/{{id}}"),
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "format": "uuid" }
                },
                "required": ["id"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_similar_item",
            "Find semantically and visually similar items for an existing item UUID.",
            "POST",
            &format!("{base_url}/v1/search/similar/{{id}}"),
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "format": "uuid" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                },
                "required": ["id"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_ingest",
            "Ingest a local file path into Casier with optional tags, category override, or dry-run.",
            "POST",
            &format!("{base_url}/v1/ingest"),
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "now": { "type": "boolean" },
                    "dry_run": { "type": "boolean" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "category_slug": { "type": "string" }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_capture_inbox",
            "Capture a note, URL, or event into the Casier inbox.",
            "POST",
            &format!("{base_url}/v1/inbox"),
            json!({
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["note", "url", "event"] },
                    "title": { "type": "string" },
                    "body_text": { "type": "string" },
                    "origin_url": { "type": "string" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "category_slug": { "type": "string" }
                },
                "required": ["kind", "body_text"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_dry_run",
            "Preview planned file moves and quarantine actions without modifying disk.",
            "GET",
            &format!("{base_url}/v1/dry-run"),
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        ),
        http_tool(
            "casier_move_item",
            "Move an item to a target category or explicit destination path.",
            "POST",
            &format!("{base_url}/v1/items/{{id}}/move"),
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "format": "uuid" },
                    "category_slug": { "type": "string" },
                    "destination_path": { "type": "string" }
                },
                "required": ["id"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_pin_item",
            "Pin or unpin an item in the Casier catalog.",
            "POST",
            &format!("{base_url}/v1/items/{{id}}/pin"),
            json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "format": "uuid" },
                    "pinned": { "type": "boolean" }
                },
                "required": ["id", "pinned"],
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_undo",
            "Undo a previous file-move batch recorded in ledger_ops.",
            "POST",
            &format!("{base_url}/v1/undo"),
            json!({
                "type": "object",
                "properties": {
                    "batch_id": { "type": "string", "format": "uuid" }
                },
                "additionalProperties": false
            }),
        ),
        http_tool(
            "casier_models",
            "List local CPU/GPU model installation status and VRAM requirements.",
            "GET",
            &format!("{base_url}/v1/models"),
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        ),
    ];

    json!({
        "manual_version": "1.0.0",
        "utcp_version": "1.0.0",
        "tools": tools,
    })
}

fn base_url_from_config(config: &CasierConfig) -> String {
    let bind = config.server.http_bind.trim().trim_end_matches('/');
    if bind.starts_with("http://") || bind.starts_with("https://") {
        bind.to_owned()
    } else {
        format!("http://{bind}")
    }
}

fn http_tool(name: &str, description: &str, method: &str, url: &str, inputs: Value) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputs": inputs,
        "tool_call_template": {
            "call_template_type": "http",
            "http_method": method,
            "url": url,
            "headers": {
                "Authorization": "Bearer ${CASIER_API_TOKEN}"
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utcp_manual_has_valid_version_and_tools() {
        let mut cfg = CasierConfig::default();
        cfg.server.http_bind = "127.0.0.1:7878".to_owned();
        let manual = build_utcp_manual(&cfg);
        assert_eq!(manual["utcp_version"], "1.0.0");
        assert_eq!(manual["manual_version"], "1.0.0");
        let tools = manual["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 12);
        for tool in tools {
            assert!(!tool["name"].as_str().unwrap_or("").is_empty());
            assert!(!tool["description"].as_str().unwrap_or("").is_empty());
            assert_eq!(tool["inputs"]["type"], "object");
            let tpl = &tool["tool_call_template"];
            assert_eq!(tpl["call_template_type"], "http");
            assert!(tpl["url"].as_str().unwrap_or("").starts_with("http://127.0.0.1:7878/v1/"));
        }
    }
}
