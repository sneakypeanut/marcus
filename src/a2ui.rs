//! A2UI v1.0 (https://a2ui.org/) surface manager for native Omarchy popups and
//! the loopback viewer. Handles `createSurface`, `updateComponents`,
//! `updateDataModel`, `deleteSurface`, RFC 6901 `@path` resolution, and
//! interactive `renderer_to_agent` actions (including ZeroClaw approval cards).

use crate::gateway::{ApprovalDecision, ApprovalPrompt};
use crate::protocol::{A2uiActionPayload, A2uiSurface};
use crate::state::SharedState;
use anyhow::{Result, bail};
use chrono::Utc;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::sync::oneshot;

/// Tracks pending A2UI approval surfaces awaiting a button click from the native
/// Omarchy popup (or browser viewer).
#[derive(Clone, Default)]
pub struct A2uiApprovalBroker {
    pending: Arc<Mutex<HashMap<String, oneshot::Sender<ApprovalDecision>>>>,
}

impl A2uiApprovalBroker {
    pub fn register(
        &self,
        state: &SharedState,
        prompt: &ApprovalPrompt,
    ) -> (String, oneshot::Receiver<ApprovalDecision>) {
        let surface_id = format!("approval-{}", prompt.request_id);
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap()
            .insert(surface_id.clone(), tx);

        let envelope = json!({
            "version": "1.0",
            "agent_to_renderer": {
                "surfaceId": surface_id,
                "createSurface": { "catalogId": "zeroclaw:approval" },
                "updateDataModel": {
                    "title": format!("Approval Required: {}", prompt.tool),
                    "detail": prompt.detail,
                    "requestId": prompt.request_id
                },
                "updateComponents": {
                    "components": [
                        {
                            "id": "root",
                            "component": "Column",
                            "properties": { "children": ["title", "detail", "actions"] }
                        },
                        {
                            "id": "title",
                            "component": "Text",
                            "properties": { "text": { "@path": "/title" }, "variant": "subtitle" }
                        },
                        {
                            "id": "detail",
                            "component": "Text",
                            "properties": { "text": { "@path": "/detail" }, "variant": "body" }
                        },
                        {
                            "id": "actions",
                            "component": "Row",
                            "properties": { "children": ["btn_approve", "btn_always", "btn_deny"] }
                        },
                        {
                            "id": "btn_approve",
                            "component": "Button",
                            "properties": {
                                "child": "Approve",
                                "action": { "name": "approve", "context": { "requestId": { "@path": "/requestId" } } }
                            }
                        },
                        {
                            "id": "btn_always",
                            "component": "Button",
                            "properties": {
                                "child": "Always Allow",
                                "action": { "name": "always", "context": { "requestId": { "@path": "/requestId" } } }
                            }
                        },
                        {
                            "id": "btn_deny",
                            "component": "Button",
                            "properties": {
                                "child": "Decline",
                                "action": { "name": "deny", "context": { "requestId": { "@path": "/requestId" } } }
                            }
                        }
                    ]
                }
            }
        });
        let _ = apply_envelope(state, &envelope);
        (surface_id, rx)
    }

    pub fn resolve_action(&self, state: &SharedState, action: &A2uiActionPayload) -> bool {
        let tx = self.pending.lock().unwrap().remove(&action.surface_id);
        let Some(tx) = tx else {
            return false;
        };
        let decision = match action.action_name.as_str() {
            "approve" => ApprovalDecision::Approve,
            "always" => ApprovalDecision::Always,
            _ => ApprovalDecision::Deny,
        };
        let _ = tx.send(decision);
        state.delete_a2ui_surface(&action.surface_id);
        true
    }

    pub fn cancel(&self, state: &SharedState, surface_id: &str) {
        self.pending.lock().unwrap().remove(surface_id);
        state.delete_a2ui_surface(surface_id);
    }
}

/// Apply an A2UI v1.0 `agent_to_renderer` JSON envelope to `SharedState`.
pub fn apply_envelope(state: &SharedState, envelope: &Value) -> Result<String> {
    let msg = envelope.get("agent_to_renderer").unwrap_or(envelope);
    let surface_id = msg
        .get("surfaceId")
        .or_else(|| msg.get("surface_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("surface-{}", &uuid::Uuid::new_v4().to_string()[..8]));

    if msg.get("deleteSurface").is_some() {
        state.delete_a2ui_surface(&surface_id);
        return Ok(surface_id);
    }

    let mut surface = state.get_a2ui_surface(&surface_id).unwrap_or(A2uiSurface {
        surface_id: surface_id.clone(),
        catalog_id: "zeroclaw:default".to_string(),
        components: Vec::new(),
        data_model: json!({}),
        updated_at: Utc::now(),
    });

    if let Some(create) = msg.get("createSurface") {
        if let Some(cat) = create.get("catalogId").and_then(Value::as_str) {
            surface.catalog_id = cat.to_string();
        }
    }

    if let Some(data) = msg.get("updateDataModel") {
        if let Some(obj) = data.as_object() {
            if let Some(model_obj) = surface.data_model.as_object_mut() {
                for (k, v) in obj {
                    model_obj.insert(k.clone(), v.clone());
                }
            } else {
                surface.data_model = data.clone();
            }
        } else {
            surface.data_model = data.clone();
        }
    }

    if let Some(update) = msg.get("updateComponents") {
        let Some(comps) = update.get("components").and_then(Value::as_array) else {
            bail!("updateComponents missing components array");
        };
        for comp in comps {
            let id = comp.get("id").and_then(Value::as_str).unwrap_or("");
            if !id.is_empty() {
                if let Some(existing) = surface
                    .components
                    .iter_mut()
                    .find(|c| c.get("id").and_then(Value::as_str) == Some(id))
                {
                    *existing = comp.clone();
                } else {
                    surface.components.push(comp.clone());
                }
            } else {
                surface.components.push(comp.clone());
            }
        }
    }

    surface.updated_at = Utc::now();
    state.upsert_a2ui_surface(surface);
    Ok(surface_id)
}

/// Convenience helper: push a rich info/status A2UI card (with a dismiss button)
/// into `SharedState` for native Omarchy popup & dashboard rendering.
pub fn push_info_card(state: &SharedState, surface_id: &str, title: &str, body: &str) -> Result<String> {
    let envelope = json!({
        "version": "1.0",
        "agent_to_renderer": {
            "surfaceId": surface_id,
            "createSurface": { "catalogId": "zeroclaw:card" },
            "updateDataModel": {
                "title": title,
                "body": body,
            },
            "updateComponents": {
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "properties": { "children": ["title", "body", "dismiss"] }
                    },
                    {
                        "id": "title",
                        "component": "Text",
                        "properties": { "text": { "@path": "/title" }, "variant": "subtitle" }
                    },
                    {
                        "id": "body",
                        "component": "Text",
                        "properties": { "text": { "@path": "/body" }, "variant": "body" }
                    },
                    {
                        "id": "dismiss",
                        "component": "Button",
                        "properties": {
                            "child": "Dismiss",
                            "action": { "name": "dismiss", "context": { "surfaceId": surface_id } }
                        }
                    }
                ]
            }
        }
    });
    apply_envelope(state, &envelope)
}

/// Convenience helper: push a structured code/diff snippet card.
pub fn push_code_card(
    state: &SharedState,
    surface_id: &str,
    title: &str,
    language: &str,
    code: &str,
) -> Result<String> {
    let envelope = json!({
        "version": "1.0",
        "agent_to_renderer": {
            "surfaceId": surface_id,
            "createSurface": { "catalogId": "zeroclaw:code" },
            "updateDataModel": {
                "title": title,
                "language": language,
                "code": code,
            },
            "updateComponents": {
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "properties": { "children": ["title", "lang", "code", "dismiss"] }
                    },
                    {
                        "id": "title",
                        "component": "Text",
                        "properties": { "text": { "@path": "/title" }, "variant": "subtitle" }
                    },
                    {
                        "id": "lang",
                        "component": "Text",
                        "properties": { "text": { "@path": "/language" }, "variant": "caption" }
                    },
                    {
                        "id": "code",
                        "component": "Text",
                        "properties": { "text": { "@path": "/code" }, "variant": "code" }
                    },
                    {
                        "id": "dismiss",
                        "component": "Button",
                        "properties": {
                            "child": "Close",
                            "action": { "name": "dismiss", "context": { "surfaceId": surface_id } }
                        }
                    }
                ]
            }
        }
    });
    apply_envelope(state, &envelope)
}

/// Convenience helper: push a multi-step progress card (e.g. background agent plan).
pub fn push_steps_card(
    state: &SharedState,
    surface_id: &str,
    title: &str,
    steps: &[(&str, &str)],
) -> Result<String> {
    let formatted: String = steps
        .iter()
        .map(|(status, label)| {
            let icon = match *status {
                "done" | "completed" => "[ok]",
                "active" | "in_progress" => "[..]",
                "failed" | "error" => "[!!]",
                _ => "[  ]",
            };
            format!("{icon} {label}")
        })
        .collect::<Vec<_>>()
        .join("\n");
    push_info_card(state, surface_id, title, &formatted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_a2ui_v1_create_update_delete_lifecycle() {
        let state = SharedState::new(
            "voice-live".to_string(),
            std::env::temp_dir().join(format!("zc-a2ui-{}", uuid::Uuid::new_v4())),
        );
        let env = json!({
            "version": "1.0",
            "agent_to_renderer": {
                "surfaceId": "demo-card",
                "createSurface": { "catalogId": "zeroclaw:popup" },
                "updateDataModel": { "heading": "Hello Omarchy" },
                "updateComponents": {
                    "components": [
                        { "id": "t1", "component": "Text", "properties": { "text": { "@path": "/heading" } } }
                    ]
                }
            }
        });
        let id = apply_envelope(&state, &env).unwrap();
        assert_eq!(id, "demo-card");
        let snap = state.snapshot();
        assert_eq!(snap.surfaces.len(), 1);
        assert_eq!(snap.surfaces[0].data_model["heading"], "Hello Omarchy");

        apply_envelope(
            &state,
            &json!({ "agent_to_renderer": { "surfaceId": "demo-card", "deleteSurface": {} } }),
        )
        .unwrap();
        assert!(state.snapshot().surfaces.is_empty());
    }

    #[tokio::test]
    async fn approval_broker_resolves_action_and_removes_surface() {
        let state = SharedState::new(
            "voice-live".to_string(),
            std::env::temp_dir().join(format!("zc-a2ui-ap-{}", uuid::Uuid::new_v4())),
        );
        let broker = A2uiApprovalBroker::default();
        let prompt = ApprovalPrompt {
            request_id: "req-99".to_string(),
            tool: "shell".to_string(),
            detail: "pkexec pacman -Syu".to_string(),
        };
        let (sid, rx) = broker.register(&state, &prompt);
        assert_eq!(state.snapshot().surfaces.len(), 1);
        assert_eq!(state.snapshot().surfaces[0].surface_id, sid);

        let handled = broker.resolve_action(
            &state,
            &A2uiActionPayload {
                surface_id: sid.clone(),
                action_name: "approve".to_string(),
                context: json!({}),
            },
        );
        assert!(handled);
        assert_eq!(rx.await.unwrap(), ApprovalDecision::Approve);
        assert!(state.snapshot().surfaces.is_empty());
    }

    #[test]
    fn expanded_card_builders_create_structured_surfaces() {
        let state = SharedState::new(
            "voice-live".to_string(),
            std::env::temp_dir().join(format!("zc-a2ui-cards-{}", uuid::Uuid::new_v4())),
        );
        push_info_card(&state, "info-1", "Status", "All systems nominal").unwrap();
        push_code_card(&state, "code-1", "Patch", "rust", "fn main() {}").unwrap();
        push_steps_card(
            &state,
            "steps-1",
            "Build Plan",
            &[("done", "Compile"), ("active", "Test"), ("pending", "Install")],
        )
        .unwrap();
        assert_eq!(state.snapshot().surfaces.len(), 3);
        let steps = state.get_a2ui_surface("steps-1").unwrap();
        assert!(steps.data_model["body"].as_str().unwrap().contains("[ok] Compile"));
    }
}
