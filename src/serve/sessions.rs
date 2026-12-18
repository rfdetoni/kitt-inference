//! Bounded in-memory session history. In-flight requests own no model resources here.
use crate::incremental::{IncrementalCommit, IncrementalState};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const TTL: Duration = Duration::from_secs(900);
const DEADLINE: Duration = Duration::from_secs(120);
const BODY: usize = 128 * 1024;
const HISTORY: usize = 512 * 1024;
const MESSAGES: usize = 256;
const OUTPUT: usize = 2048;
pub const REPLAY: usize = 128 * 1024;

type Error = (&'static str, &'static str);
const INVALID: Error = ("400 Bad Request", "invalid_request");
const MISSING: Error = ("404 Not Found", "session_not_found");
const GONE: Error = ("410 Gone", "session_expired");
const LARGE: Error = ("413 Payload Too Large", "session_limit");
const QUOTA: Error = ("429 Too Many Requests", "session_quota");
const IN_FLIGHT: Error = ("409 Conflict", "in_flight");
const REUSE: Error = ("409 Conflict", "request_id_reused");
const CANCELED: Error = ("409 Conflict", "cancelled");

#[derive(Default)]
pub struct Sessions(Mutex<HashMap<String, Session>>);

struct Session {
    owner: u64,
    cache_owner: u64,
    creation: String,
    model: String,
    epoch: String,
    ctx: usize,
    until: Instant,
    deleted: bool,
    revision: u64,
    messages: Vec<Value>,
    incremental: IncrementalState,
    active: Option<Active>,
    last: Option<Replay>,
    committed_ids: HashSet<String>,
    cancelled: Option<String>,
}

struct Active {
    id: String,
    body: Vec<u8>,
    until: Instant,
    cancelled: bool,
}

struct Replay {
    id: String,
    body: Vec<u8>,
    message: Value,
    terminal: Value,
}

pub enum Admission {
    Reply(&'static str, Value),
    Replay { message: Value, terminal: Value },
    Generate { chat: Vec<u8>, ticket: Ticket },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    model: String,
    request_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generate {
    base_revision: u64,
    request_id: String,
    append: Vec<Value>,
    generation: serde_json::Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cancel {
    request_id: String,
}

pub enum Route<'a> {
    Create,
    Generate(&'a str),
    Cancel(&'a str),
    Delete(&'a str),
}

pub fn route<'a>(method: &str, path: &'a str) -> Option<Route<'a>> {
    if method == "POST" && path == "/v1/sessions" {
        return Some(Route::Create);
    }
    let rest = path.strip_prefix("/v1/sessions/")?;
    let (id, action) = rest.split_once('/').unwrap_or((rest, ""));
    if id.len() != 48 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    match (method, action) {
        ("POST", "generate") => Some(Route::Generate(id)),
        ("POST", "cancel") => Some(Route::Cancel(id)),
        ("DELETE", "") => Some(Route::Delete(id)),
        _ => None,
    }
}

pub fn limits() -> Value {
    json!({"max_body_bytes": BODY, "max_messages": MESSAGES, "max_output_tokens": OUTPUT,
        "ttl_seconds": TTL.as_secs(), "max_replay_bytes": REPLAY})
}

fn request_id(id: &str) -> Result<(), Error> {
    if id.is_empty() || id.len() > 128 || !id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(INVALID);
    }
    Ok(())
}

impl Session {
    fn info(&self, id: &str) -> Value {
        json!({"id": id, "revision": self.revision, "model": self.model,
            "model_fingerprint": null, "context_window": self.ctx, "ttl_seconds": TTL.as_secs()})
    }
}

impl Sessions {
    pub fn admit(
        self: &Arc<Self>,
        route: Route<'_>,
        owner: u64,
        body: &[u8],
        model: Option<(&str, &str, usize)>,
    ) -> Result<Admission, Error> {
        if body.len() > BODY {
            return Err(LARGE);
        }
        let now = Instant::now();
        let mut sessions = self.0.lock().unwrap();
        sessions.retain(|_, s| {
            if now >= s.until {
                s.messages = Vec::new();
                s.incremental = IncrementalState::default();
                s.last = None;
                s.active = None;
            }
            now < s.until + TTL
        });
        let (id, generate) = match route {
            Route::Create => {
                let q: Create = serde_json::from_slice(body).map_err(|_| INVALID)?;
                request_id(&q.request_id)?;
                for (id, s) in sessions.iter() {
                    if s.owner == owner && s.creation == q.request_id && now < s.until && !s.deleted
                    {
                        if s.model != q.model {
                            return Err(REUSE);
                        }
                        if !model.is_some_and(|(_, epoch, _)| epoch == s.epoch) {
                            return Err(GONE);
                        }
                        return Ok(Admission::Reply("201 Created", s.info(id)));
                    }
                }
                let (name, epoch, ctx) =
                    model.ok_or(("503 Service Unavailable", "model_unavailable"))?;
                if name != q.model {
                    return Err(("409 Conflict", "model_mismatch"));
                }
                if sessions.len() >= 32
                    || sessions.values().filter(|s| s.owner == owner).count() >= 8
                {
                    return Err(QUOTA);
                }
                let mut bytes = [0; 24];
                getrandom::getrandom(&mut bytes)
                    .map_err(|_| ("503 Service Unavailable", "unavailable"))?;
                let id: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
                let cache_owner = u64::from_le_bytes(bytes[..8].try_into().unwrap());
                let s = Session {
                    owner,
                    cache_owner,
                    creation: q.request_id,
                    model: name.into(),
                    epoch: epoch.into(),
                    ctx,
                    until: now + TTL,
                    deleted: false,
                    revision: 0,
                    messages: vec![],
                    incremental: IncrementalState::default(),
                    active: None,
                    last: None,
                    committed_ids: HashSet::new(),
                    cancelled: None,
                };
                let info = s.info(&id);
                sessions.insert(id, s);
                return Ok(Admission::Reply("201 Created", info));
            }
            Route::Generate(id) => (id, true),
            Route::Cancel(id) | Route::Delete(id) => (id, false),
        };
        let s = sessions
            .get_mut(id)
            .filter(|s| s.owner == owner)
            .ok_or(MISSING)?;
        if matches!(route, Route::Delete(_)) {
            s.deleted = true;
            s.active = None;
            s.messages = Vec::new();
            s.incremental = IncrementalState::default();
            s.last = None;
            return Ok(Admission::Reply("200 OK", json!({"deleted": true})));
        }
        if s.deleted || now >= s.until || !model.is_some_and(|(_, epoch, _)| epoch == s.epoch) {
            return Err(GONE);
        }
        if !generate {
            let q: Cancel = serde_json::from_slice(body).map_err(|_| INVALID)?;
            request_id(&q.request_id)?;
            let (status, state) = if let Some(active) = &mut s.active
                && active.id == q.request_id
            {
                active.cancelled = true;
                ("202 Accepted", "pending")
            } else if s.last.as_ref().is_some_and(|r| r.id == q.request_id) {
                ("200 OK", "committed")
            } else if s.cancelled.as_ref() == Some(&q.request_id) {
                ("200 OK", "cancelled")
            } else {
                return Err(("404 Not Found", "request_not_found"));
            };
            return Ok(Admission::Reply(
                status,
                json!({"status": state, "revision": s.revision}),
            ));
        }
        let mut q: Generate = serde_json::from_slice(body).map_err(|_| INVALID)?;
        request_id(&q.request_id)?;
        if let Some(last) = &s.last
            && last.id == q.request_id
        {
            if last.body != body {
                return Err(REUSE);
            }
            return Ok(Admission::Replay {
                message: last.message.clone(),
                terminal: last.terminal.clone(),
            });
        }
        if s.committed_ids.contains(&q.request_id) {
            return Err(REUSE);
        }
        if let Some(active) = &s.active {
            if active.id == q.request_id && active.body != body {
                return Err(REUSE);
            }
            return Err(IN_FLIGHT);
        }
        if q.base_revision != s.revision {
            return Err(("409 Conflict", "revision_conflict"));
        }
        if q.append.is_empty() {
            return Err(INVALID);
        }
        for m in &q.append {
            let fields = m.as_object().ok_or(INVALID)?;
            let role = m["role"].as_str().ok_or(INVALID)?;
            if fields.len() != 2
                || !m["content"].is_string()
                || !matches!(role, "system" | "user" | "assistant")
                || (s.revision != 0 && role != "user")
            {
                return Err(INVALID);
            }
        }
        if q.append.last().and_then(|m| m["role"].as_str()) != Some("user") {
            return Err(INVALID);
        }
        let max = q
            .generation
            .remove("max_tokens")
            .map_or(Some(OUTPUT as u64), |v| v.as_u64())
            .ok_or(INVALID)?;
        if max == 0 || max > OUTPUT as u64 {
            return Err(LARGE);
        }
        for (k, v) in &q.generation {
            let valid = match k.as_str() {
                "seed" => v.as_u64().is_some(),
                "temperature" => v.as_f64().is_some_and(|n| (0.0..=2.0).contains(&n)),
                "top_p" => v.as_f64().is_some_and(|n| n > 0.0 && n <= 1.0),
                "stream" => v == true,
                _ => false,
            };
            if !valid {
                return Err(INVALID);
            }
        }
        let mut messages = s.messages.clone();
        messages.append(&mut q.append);
        if messages.len() >= MESSAGES
            || serde_json::to_vec(&messages).unwrap().len() > HISTORY - REPLAY
        {
            return Err(LARGE);
        }
        q.generation.insert("max_tokens".into(), json!(max));
        q.generation.insert("stream".into(), json!(true));
        q.generation.insert("messages".into(), json!(messages));
        let mut rollback = [0; 8];
        getrandom::getrandom(&mut rollback)
            .map_err(|_| ("503 Service Unavailable", "unavailable"))?;
        s.active = Some(Active {
            id: q.request_id.clone(),
            body: body.to_vec(),
            until: now + DEADLINE,
            cancelled: false,
        });
        Ok(Admission::Generate {
            chat: serde_json::to_vec(&q.generation).unwrap(),
            ticket: Ticket {
                store: self.clone(),
                session: id.into(),
                id: q.request_id,
                messages,
                owner,
                cache_owner: s.cache_owner,
                epoch: s.epoch.clone(),
                rollback_owner: u64::from_le_bytes(rollback),
                committed: false,
                prompt_commit: None,
            },
        })
    }

    pub fn invalidate(&self) {
        let mut all = self.0.lock().unwrap();
        for s in all.values_mut() {
            s.until = Instant::now();
            s.messages = Vec::new();
            s.incremental = IncrementalState::default();
            s.last = None;
        }
    }
}

pub struct Ticket {
    store: Arc<Sessions>,
    session: String,
    id: String,
    messages: Vec<Value>,
    pub owner: u64,
    pub cache_owner: u64,
    pub epoch: String,
    rollback_owner: u64,
    committed: bool,
    pub prompt_commit: Option<IncrementalCommit>,
}

impl Ticket {
    pub fn prepare<T>(&self, f: impl FnOnce(&IncrementalState) -> T) -> Result<T, Error> {
        let all = self.store.0.lock().unwrap();
        let s = all.get(&self.session).ok_or(GONE)?;
        active(s, &self.id)?;
        let state = s.incremental.clone();
        drop(all);
        let prepared = f(&state);
        self.check()?;
        Ok(prepared)
    }

    pub fn check(&self) -> Result<(), Error> {
        let all = self.store.0.lock().unwrap();
        let s = all.get(&self.session).ok_or(GONE)?;
        active(s, &self.id).map(|_| ())
    }

    pub fn commit(&mut self, message: Value, mut terminal: Value) -> Result<Value, Error> {
        let mut all = self.store.0.lock().unwrap();
        let s = all.get_mut(&self.session).ok_or(GONE)?;
        active(s, &self.id)?;
        if message.to_string().len() + terminal.to_string().len() > REPLAY {
            return Err(LARGE);
        }
        let a = s.active.take().unwrap();
        self.messages
            .push(json!({"role": "assistant", "content": message["content"]}));
        s.messages = std::mem::take(&mut self.messages);
        s.revision += 1;
        if let Some(c) = self.prompt_commit.take() {
            s.incremental.apply_commit(c);
        } else {
            s.incremental = IncrementalState::default();
        }
        terminal["committed"] = json!(true);
        terminal["revision"] = json!(s.revision);
        s.committed_ids.insert(a.id.clone());
        s.last = Some(Replay {
            id: a.id,
            body: a.body,
            message,
            terminal: terminal.clone(),
        });
        self.committed = true;
        Ok(terminal)
    }
}

fn active<'a>(s: &'a Session, id: &str) -> Result<&'a Active, Error> {
    let now = Instant::now();
    if s.deleted || now >= s.until {
        return Err(GONE);
    }
    let a = s.active.as_ref().filter(|a| a.id == id).ok_or(CANCELED)?;
    if a.cancelled || now >= a.until {
        return Err(CANCELED);
    }
    Ok(a)
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut all = self.store.0.lock().unwrap();
        if let Some(s) = all.get_mut(&self.session)
            && s.active.as_ref().is_some_and(|a| a.id == self.id)
            && let Some(a) = s.active.take()
        {
            // Abandon physical prefixes from a transaction that did not confirm.
            s.cache_owner = self.rollback_owner;
            if a.cancelled {
                s.cancelled = Some(a.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: Option<(&str, &str, usize)> = Some(("m", "load-a", 8192));

    #[test]
    fn bounded_transactions_replay_cancel_and_isolate() {
        let store = Arc::new(Sessions::default());
        let create = |key: &str| {
            let body = json!({"request_id": key, "model": "m"}).to_string();
            let Admission::Reply(_, info) = store
                .admit(Route::Create, 7, body.as_bytes(), MODEL)
                .unwrap()
            else {
                panic!("expected creation response");
            };
            info["id"].as_str().unwrap().to_owned()
        };
        let a = create("create-a");
        let b = create("create-b");
        assert_eq!(a, create("create-a"));
        let body = |revision, id: &str| {
            json!({
                "request_id": id, "base_revision": revision, "generation": {"max_tokens": 5},
                "append": [{"role": "user", "content": "Café 🦀"}]
            })
            .to_string()
        };
        let start = |session: &str, request: &str| {
            let Admission::Generate { chat, ticket } = store
                .admit(Route::Generate(session), 7, request.as_bytes(), MODEL)
                .unwrap()
            else {
                panic!("expected new generation");
            };
            (serde_json::from_slice::<Value>(&chat).unwrap(), ticket)
        };
        let first = body(0, "first");
        let c = create("create-c");
        let (_, cancelled_during_prepare) = start(&c, &first);
        assert_eq!(cancelled_during_prepare.prepare(|_| {
            assert!(matches!(store.admit(Route::Cancel(&c), 7, br#"{"request_id":"first"}"#, MODEL),
                Ok(Admission::Reply("202 Accepted", _))));
        }), Err(CANCELED));
        drop(cancelled_during_prepare);
        let (_, mut ticket) = start(&a, &first);
        assert!(matches!(
            store.admit(Route::Generate(&a), 7, body(0, "race").as_bytes(), MODEL),
            Err(IN_FLIGHT)
        ));
        assert!(matches!(
            store.admit(Route::Generate(&a), 8, first.as_bytes(), MODEL),
            Err(MISSING)
        ));
        let (_, mut second_session) = start(&b, &first);
        assert_ne!(ticket.cache_owner, second_session.cache_owner);
        let message = json!({"role": "assistant", "content": "sim 🦀"});
        let terminal = json!({"usage": {"prompt_tokens": 10}, "choices": []});
        assert_eq!(
            second_session
                .commit(message.clone(), terminal.clone())
                .unwrap()["revision"],
            1
        );
        let committed = ticket.commit(message.clone(), terminal.clone()).unwrap();
        assert_eq!(committed["revision"], 1);
        assert!(matches!(
            store.admit(Route::Generate(&a), 7, body(1, "first").as_bytes(), MODEL),
            Err(REUSE)
        ));
        let Admission::Replay {
            message: replay,
            terminal,
        } = store
            .admit(Route::Generate(&a), 7, first.as_bytes(), MODEL)
            .unwrap()
        else {
            panic!("expected replay");
        };
        assert_eq!(replay, message);
        assert_eq!(terminal, committed);
        let next = body(1, "next");
        let (chat, mut pending) = start(&a, &next);
        assert_eq!(chat["messages"][1], message);
        assert!(matches!(
            store.admit(Route::Cancel(&a), 7, br#"{"request_id":"next"}"#, MODEL),
            Ok(Admission::Reply("202 Accepted", _))
        ));
        assert_eq!(pending.commit(message.clone(), json!({})), Err(CANCELED));
        let abandoned_owner = pending.cache_owner;
        drop(pending);
        let (_, mut replacement) = start(&a, &body(1, "replacement"));
        assert_ne!(replacement.cache_owner, abandoned_owner);
        assert_eq!(
            replacement.commit(message, json!({})).unwrap()["revision"],
            2
        );
        assert!(matches!(
            store.admit(Route::Generate(&a), 7, body(2, "first").as_bytes(), MODEL),
            Err(REUSE)
        ));
        store.invalidate();
        assert!(matches!(
            store.admit(Route::Generate(&a), 7, body(2, "old").as_bytes(), MODEL),
            Err(GONE)
        ));
    }
}
