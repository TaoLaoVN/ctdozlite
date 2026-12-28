//! "Trợ lý AI nhóm" window: pick groups, summarize them, review folder suggestions.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use super::*;
use crate::ai_digest::{self, FolderSuggestion};

/// Time windows offered for a summary: label and length in hours.
const PERIODS: &[(&str, i64)] = &[
    ("24 giờ", 24),
    ("3 ngày", 72),
    ("7 ngày", 168),
    ("30 ngày", 720),
];

/// Result of a background AI job. A `job` id that is no longer current is dropped.
pub enum AiDigestEvent {
    Progress { job: u64, text: String },
    Summary { job: u64, thread_id: String, name: String, result: Result<String, String> },
    Folders { job: u64, result: Result<Vec<FolderSuggestion>, String> },
    Done { job: u64 },
    /// Saved choices of `uin`: allowed group ids and (thread id, name, last summary).
    Loaded { uin: String, result: Result<(HashSet<String>, Vec<(String, String, String)>), String> },
    OptInFailed { uin: String, message: String },
    ConnectionTested { models: Vec<String>, message: String },
}

pub(super) struct GroupResult {
    thread_id: String,
    name: String,
    result: Result<String, String>,
}

/// Saves opt-in changes off the UI thread. Every flush writes the latest choice under one lock,
/// so quick on/off clicks cannot be saved in the wrong order.
#[derive(Default)]
struct OptInWriter {
    uin: String,
    pending: Mutex<HashMap<String, bool>>,
    writing: Mutex<()>,
}

impl OptInWriter {
    fn set(&self, thread_id: &str, on: bool) {
        let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        pending.insert(thread_id.to_string(), on);
    }

    fn flush(&self) -> anyhow::Result<()> {
        let _writing = self.writing.lock().unwrap_or_else(PoisonError::into_inner);
        let changes =
            std::mem::take(&mut *self.pending.lock().unwrap_or_else(PoisonError::into_inner));
        if changes.is_empty() {
            return Ok(());
        }
        let db = crate::store::db_path_for_account(&self.uin);
        let saved = crate::store::MessageStore::open(&db).and_then(|mut store| {
            changes
                .iter()
                .try_for_each(|(id, on)| ai_digest::set_group_allowed(&mut store, id, *on))
        });
        if saved.is_err() {
            // Keep the choices for the next flush, unless the user changed them meanwhile.
            let mut pending = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
            for (id, on) in changes {
                pending.entry(id).or_insert(on);
            }
        }
        saved
    }
}

pub(super) struct AiDigestState {
    open: bool,
    loading: bool,
    /// Reload the saved choices the next time the window opens.
    stale: bool,
    /// Group to summarize (or show, when it is off) once the choices are loaded.
    after_load: Option<(String, String)>,
    opt_in: Arc<OptInWriter>,
    /// Account the lists below belong to; `None` until loaded.
    loaded_for: Option<String>,
    allowed: HashSet<String>,
    filter: String,
    hours: i64,
    job: u64,
    running: bool,
    progress: String,
    cancel: Arc<AtomicBool>,
    results: Vec<GroupResult>,
    suggestions: Vec<(bool, FolderSuggestion)>,
    error: Option<String>,
    /// Model ids returned by the last connection test.
    pub(super) models: Vec<String>,
    /// API key being typed in Settings; stored only by "Lưu", encrypted.
    pub(super) key_draft: String,
}

impl Default for AiDigestState {
    fn default() -> Self {
        Self {
            open: false,
            loading: false,
            stale: false,
            after_load: None,
            opt_in: Arc::default(),
            loaded_for: None,
            allowed: HashSet::new(),
            filter: String::new(),
            hours: 24,
            job: 0,
            running: false,
            progress: String::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            results: Vec::new(),
            suggestions: Vec::new(),
            error: None,
            models: Vec::new(),
            key_draft: String::new(),
        }
    }
}

impl AiDigestState {
    /// Stop the running job, if any, and ignore whatever it still sends.
    pub(super) fn stop_job(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.job += 1;
        self.running = false;
        self.progress.clear();
    }

    pub(super) fn close(&mut self) {
        self.open = false;
        self.stale = !self.running;
    }

    pub(super) fn is_open(&self) -> bool {
        self.open
    }
}

/// What a background job needs; owns its data so it never touches GUI state.
struct Job {
    id: u64,
    uin: String,
    endpoint: (String, String, String),
    groups: Vec<(String, String)>,
    opt_in: Arc<OptInWriter>,
    cancel: Arc<AtomicBool>,
    tx: Sender<GuiEvent>,
    ctx: egui::Context,
}

impl Job {
    fn send(&self, event: AiDigestEvent) {
        let _ = self.tx.send(GuiEvent::AiDigest(event));
        self.ctx.request_repaint();
    }

    /// Report progress; `false` when the user pressed stop.
    fn progress(&self, text: String) -> bool {
        self.send(AiDigestEvent::Progress { job: self.id, text });
        !self.cancel.load(Ordering::Relaxed)
    }

    fn endpoint(&self) -> anyhow::Result<crate::llm::LlmEndpoint> {
        let (url, key, model) = &self.endpoint;
        ai_digest::checked_endpoint(url, key, model)
    }

    /// Messages of one group, re-checking the opt-in in the database right before use.
    fn read_group(&self, thread_id: &str) -> anyhow::Result<(Vec<crate::store::StoredMessage>, bool)> {
        self.opt_in.flush()?;
        let store = crate::store::MessageStore::open(&crate::store::db_path_for_account(&self.uin))?;
        if !ai_digest::group_allowed(&store, thread_id) {
            anyhow::bail!("Nhóm này chưa được bật cho AI đọc");
        }
        let attachments = crate::thread_script::privacy_allowed(&store, thread_id);
        Ok((store.messages_for_all(thread_id)?, attachments))
    }

    async fn summarize(&self, hours: i64) {
        let ep = match self.endpoint() {
            Ok(ep) => ep,
            Err(e) => return self.fail_all(&e.to_string()),
        };
        let since_ms = (crate::login::unix_now() - hours * 3600) * 1000;
        let total = self.groups.len();
        for (i, (thread_id, name)) in self.groups.iter().enumerate() {
            if self.cancel.load(Ordering::Relaxed) {
                break;
            }
            let result = async {
                let (rows, attachments) = self.read_group(thread_id)?;
                let input = ai_digest::build_digest_input(&rows, since_ms, attachments);
                let mut text = ai_digest::summarize_group(&ep, name, &input, |done, calls| {
                    self.progress(format!(
                        "Nhóm {}/{total}: {name} (phần {}/{calls})",
                        i + 1,
                        done + 1
                    ))
                })
                .await?;
                text.push_str(&format!("\n\nĐã đọc {} tin nhắn.", input.message_count));
                if input.skipped > 0 {
                    text.push_str(&format!(
                        " Nhóm quá nhiều tin nên {} tin cũ hơn chưa được đọc.",
                        input.skipped
                    ));
                }
                if let Ok(mut store) =
                    crate::store::MessageStore::open(&crate::store::db_path_for_account(&self.uin))
                {
                    let _ = store.thread_kv_set(thread_id, ai_digest::SUMMARY_KEY, &text);
                }
                anyhow::Ok(text)
            }
            .await
            .map_err(|e| e.to_string());
            self.send(AiDigestEvent::Summary {
                job: self.id,
                thread_id: thread_id.clone(),
                name: name.clone(),
                result,
            });
        }
    }

    async fn suggest(&self, existing: Vec<String>) {
        let result = async {
            let ep = self.endpoint()?;
            let mut samples = Vec::with_capacity(self.groups.len());
            for (thread_id, name) in &self.groups {
                let (rows, _) = self.read_group(thread_id)?;
                samples.push(ai_digest::build_group_sample(thread_id, name, &rows));
            }
            ai_digest::suggest_folders(&ep, &samples, &existing, |done, total| {
                self.progress(format!("Đang xếp thư mục (phần {}/{total})", done + 1))
            })
            .await
        }
        .await
        .map_err(|e| e.to_string());
        self.send(AiDigestEvent::Folders { job: self.id, result });
    }

    fn fail_all(&self, message: &str) {
        self.send(AiDigestEvent::Folders { job: self.id, result: Err(message.to_string()) });
    }
}

/// Run async work on its own thread, off the UI thread.
fn spawn_async<F, Fut>(work: F)
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = ()>,
{
    std::thread::spawn(move || {
        match tokio::runtime::Builder::new_current_thread().enable_all().build() {
            Ok(rt) => rt.block_on(work()),
            Err(e) => logger::log_error("ai_digest", &e.to_string()),
        }
    });
}

impl ZaloGuiApp {
    pub(super) fn open_ai_digest(&mut self) {
        self.ai_digest.open = true;
    }

    /// Open the window for one group: summarize it when allowed, else show it ready to turn on.
    pub(super) fn open_ai_digest_for(&mut self, thread_id: &str) {
        if self.settings.hidden_threads.contains(thread_id) {
            self.show_toast("Nhóm đang ẩn nên không gửi cho AI");
            return;
        }
        let Some(name) = self.threads.iter().find(|t| t.id == thread_id).map(|t| t.name.clone())
        else {
            return;
        };
        self.ai_digest.open = true;
        self.load_ai_digest_if_needed();
        self.ai_digest.after_load = Some((thread_id.to_string(), name));
        self.run_after_load();
    }

    fn run_after_load(&mut self) {
        if self.ai_digest.loading {
            return;
        }
        let Some((thread_id, name)) = self.ai_digest.after_load.take() else {
            return;
        };
        if !self.ai_digest.allowed.contains(&thread_id) {
            self.ai_digest.filter = name;
        } else if !self.ai_digest.running {
            self.start_ai_job(vec![(thread_id, name)], false);
        }
    }

    /// Save the AI settings; a typed key goes to the encrypted store, never to app_settings.json.
    pub(super) fn save_ai_settings(&mut self) {
        let key = self.ai_digest.key_draft.trim().to_string();
        if !key.is_empty() {
            if let Err(e) = crate::auth::keychain_set(&key) {
                self.show_toast(format!("Không lưu được API key: {e}"));
                return;
            }
            self.ai_digest.key_draft.clear();
            self.settings.llm_api_key.clear();
        }
        self.settings.save();
        self.show_toast("Đã lưu cấu hình AI");
    }

    pub(super) fn handle_ai_digest_event(&mut self, event: AiDigestEvent) {
        let st = &mut self.ai_digest;
        match event {
            AiDigestEvent::Progress { job, text } if job == st.job => st.progress = text,
            AiDigestEvent::Summary { job, thread_id, name, result } if job == st.job => {
                st.results.retain(|r| r.thread_id != thread_id);
                st.results.push(GroupResult { thread_id, name, result });
            }
            AiDigestEvent::Folders { job, result } if job == st.job => match result {
                Ok(list) if list.is_empty() => {
                    st.error = Some("AI không tìm thấy thư mục nào phù hợp".into());
                }
                Ok(list) => st.suggestions = list.into_iter().map(|f| (true, f)).collect(),
                Err(e) => st.error = Some(e),
            },
            AiDigestEvent::Done { job } if job == st.job => {
                st.running = false;
                st.progress.clear();
            }
            AiDigestEvent::Loaded { uin, result } if st.loaded_for.as_ref() == Some(&uin) => {
                st.loading = false;
                match result {
                    Ok((allowed, saved)) => {
                        st.allowed = allowed;
                        st.results = saved
                            .into_iter()
                            .map(|(thread_id, name, text)| GroupResult { thread_id, name, result: Ok(text) })
                            .collect();
                    }
                    Err(e) => st.error = Some(format!("Không mở được dữ liệu tin nhắn: {e}")),
                }
                self.run_after_load();
            }
            AiDigestEvent::OptInFailed { uin, message } if st.loaded_for.as_ref() == Some(&uin) => {
                st.stale = true;
                self.show_toast(format!("Không lưu được lựa chọn: {message}"));
            }
            AiDigestEvent::ConnectionTested { models, message } => {
                st.models = models;
                self.llm_test_pending = false;
                self.llm_test_result = Some(message);
            }
            _ => {}
        }
    }

    /// Settings → "Kiểm tra kết nối": list the models and send one tiny request.
    pub(super) fn test_ai_connection(&mut self) {
        let s = &self.settings;
        let (url, model) = (s.llm_base_url.trim().to_string(), s.llm_model.trim().to_string());
        let draft = self.ai_digest.key_draft.trim().to_string();
        let key = if draft.is_empty() { crate::auth::resolve_key(&s.llm_api_key).0 } else { draft };
        let (tx, ctx) = (self.event_tx.clone(), self.egui_ctx.clone());
        self.llm_test_pending = true;
        self.llm_test_result = Some("Đang kiểm tra…".into());
        spawn_async(move || async move {
            let (models, message) = match ai_digest::validate_base_url(&url) {
                Err(e) => (Vec::new(), e.to_string()),
                Ok(()) => {
                    let models = crate::llm::fetch_models(&url, &key).await;
                    let message = if !model.is_empty() {
                        let ep = crate::llm::resolve_endpoint((&url, &key, &model));
                        match crate::llm::chat_completions(&ep, "Trả lời ngắn.", "Trả lời: OK").await {
                            Ok(_) => "Kết nối tốt".to_string(),
                            Err(e) => format!("Lỗi: {e}"),
                        }
                    } else if models.is_empty() {
                        "Không lấy được danh sách model: kiểm tra API key hoặc tự nhập tên model".to_string()
                    } else {
                        format!("Tìm thấy {} model, hãy chọn một", models.len())
                    };
                    (models, message)
                }
            };
            let _ = tx.send(GuiEvent::AiDigest(AiDigestEvent::ConnectionTested { models, message }));
            ctx.request_repaint();
        });
    }

    /// Read the saved choices on a background thread: the database can be busy during a sync.
    fn load_ai_digest_if_needed(&mut self) {
        let same_account = self.ai_digest.loaded_for.as_deref() == Some(self.user_uin.as_str());
        if same_account && !self.ai_digest.stale {
            return;
        }
        if !same_account {
            self.ai_digest.stop_job();
            let st = &mut self.ai_digest;
            st.allowed.clear();
            st.results.clear();
            st.suggestions.clear();
            st.after_load = None;
            st.opt_in = Arc::new(OptInWriter { uin: self.user_uin.clone(), ..Default::default() });
            st.loaded_for = Some(self.user_uin.clone());
        }
        let st = &mut self.ai_digest;
        st.stale = false;
        st.loading = true;
        st.error = None;
        let opt_in = st.opt_in.clone();
        let groups: Vec<(String, String)> = self
            .threads
            .iter()
            .filter(|t| t.is_group && !self.settings.hidden_threads.contains(&t.id))
            .map(|t| (t.id.clone(), t.name.clone()))
            .collect();
        let (tx, ctx) = (self.event_tx.clone(), self.egui_ctx.clone());
        std::thread::spawn(move || {
            let load = || -> anyhow::Result<_> {
                opt_in.flush()?;
                let db = crate::store::db_path_for_account(&opt_in.uin);
                let store = crate::store::MessageStore::open(&db)?;
                let mut allowed = HashSet::new();
                let mut saved = Vec::new();
                for (id, name) in groups {
                    if !ai_digest::group_allowed(&store, &id) {
                        continue;
                    }
                    if let Some(text) = store.thread_kv_get(&id, ai_digest::SUMMARY_KEY) {
                        saved.push((id.clone(), name, text));
                    }
                    allowed.insert(id);
                }
                Ok((allowed, saved))
            };
            let result = load().map_err(|e| e.to_string());
            let _ = tx.send(GuiEvent::AiDigest(AiDigestEvent::Loaded { uin: opt_in.uin.clone(), result }));
            ctx.request_repaint();
        });
    }
    fn start_ai_job(&mut self, groups: Vec<(String, String)>, folders: bool) {
        self.ai_digest.stop_job();
        let st = &mut self.ai_digest;
        st.cancel = Arc::new(AtomicBool::new(false));
        st.running = true;
        st.error = None;
        st.progress = "Đang chuẩn bị…".into();
        if folders {
            st.suggestions.clear();
        }
        let hours = st.hours;
        let s = &self.settings;
        let existing: Vec<String> = s.chat_folders.iter().map(|f| f.name.clone()).collect();
        let job = Job {
            id: st.job,
            uin: self.user_uin.clone(),
            endpoint: (s.llm_base_url.clone(), s.llm_api_key.clone(), s.llm_model.clone()),
            groups,
            opt_in: st.opt_in.clone(),
            cancel: st.cancel.clone(),
            tx: self.event_tx.clone(),
            ctx: self.egui_ctx.clone(),
        };
        spawn_async(move || async move {
            if folders {
                job.suggest(existing).await;
            } else {
                job.summarize(hours).await;
            }
            job.send(AiDigestEvent::Done { job: job.id });
        });
    }

    fn set_ai_group_allowed(&mut self, thread_id: &str, on: bool) {
        let st = &mut self.ai_digest;
        if on {
            st.allowed.insert(thread_id.to_string());
        } else {
            st.allowed.remove(thread_id);
        }
        st.opt_in.set(thread_id, on);
        let opt_in = st.opt_in.clone();
        let (tx, ctx) = (self.event_tx.clone(), self.egui_ctx.clone());
        std::thread::spawn(move || {
            if let Err(e) = opt_in.flush() {
                let event = AiDigestEvent::OptInFailed { uin: opt_in.uin.clone(), message: e.to_string() };
                let _ = tx.send(GuiEvent::AiDigest(event));
                ctx.request_repaint();
            }
        });
    }
    /// Add the ticked suggestions to the chat folders. A group moves out of the folders it was
    /// hand-assigned to only when the user removes it there; nothing is deleted here.
    fn apply_ai_folders(&mut self) {
        let mut added = 0;
        for (on, sug) in std::mem::take(&mut self.ai_digest.suggestions) {
            if !on {
                continue;
            }
            let key = sug.name.to_lowercase();
            let folders = &mut self.settings.chat_folders;
            let i = match folders.iter().position(|f| f.name.to_lowercase() == key) {
                Some(i) => i,
                None => {
                    folders.push(ChatFolder { name: sug.name, ..Default::default() });
                    folders.len() - 1
                }
            };
            for id in sug.thread_ids {
                if !folders[i].thread_ids.contains(&id) {
                    folders[i].thread_ids.push(id);
                    added += 1;
                }
            }
        }
        self.settings.save();
        self.show_toast(format!("Đã xếp {added} nhóm vào thư mục"));
    }

    pub(super) fn render_ai_digest_window(&mut self, ctx: &egui::Context, pal: &ThemePalette) {
        if !self.ai_digest.open {
            return;
        }
        self.load_ai_digest_if_needed();

        // PIN-hidden conversations are never listed or sent.
        let groups: Vec<(String, String)> = self
            .threads
            .iter()
            .filter(|t| t.is_group && !self.settings.hidden_threads.contains(&t.id))
            .map(|t| (t.id.clone(), t.name.clone()))
            .collect();
        let selected: Vec<(String, String)> = groups
            .iter()
            .filter(|(id, _)| self.ai_digest.allowed.contains(id))
            .cloned()
            .collect();

        let mut open = true;
        let mut toggle: Option<(String, bool)> = None;
        let mut start: Option<bool> = None;
        let mut stop = false;
        let mut apply = false;
        let mut open_settings = false;
        let screen = ctx.content_rect();
        let muted = |text: String| RichText::new(text).size(11.5).color(pal.text_muted);
        let strong = |text: &str| RichText::new(text).size(13.0).strong().color(pal.text_primary);

        egui::Window::new("Trợ lý AI nhóm")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_size([
                (screen.width() - 24.0).clamp(260.0, 560.0),
                (screen.height() - 160.0).clamp(240.0, 560.0),
            ])
            .show(ctx, |ui| {
                let host = reqwest::Url::parse(self.settings.llm_base_url.trim())
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_string));
                match host {
                    Some(host) => ui.label(muted(format!(
                        "Tin nhắn của các nhóm bạn bật, gồm cả tin của người khác, sẽ được gửi tới {host}."
                    ))),
                    None => ui.label(muted("Chưa cấu hình dịch vụ AI.".into())),
                };
                if ui.small_button("Cấu hình AI…").clicked() {
                    open_settings = true;
                }
                ui.separator();

                let st = &mut self.ai_digest;
                ui.label(strong(&format!("Nhóm AI được đọc ({}/{})", selected.len(), groups.len())));
                ui.add(
                    egui::TextEdit::singleline(&mut st.filter)
                        .hint_text("Tìm nhóm…")
                        .desired_width(f32::INFINITY),
                );
                let needle = fold_vn_search(&st.filter.trim().to_lowercase());
                let shown: Vec<&(String, String)> = groups
                    .iter()
                    .filter(|(_, name)| {
                        needle.is_empty()
                            || fold_vn_search(&name.to_lowercase()).contains(&needle)
                    })
                    .collect();
                egui::ScrollArea::vertical()
                    .id_salt("ai_digest_groups")
                    .max_height(150.0)
                    .auto_shrink([false, true])
                    .show_rows(ui, 20.0, shown.len(), |ui, range| {
                        for (id, name) in &shown[range] {
                            let mut on = st.allowed.contains(id);
                            let row = egui::Checkbox::new(&mut on, name.as_str());
                            if ui.add_enabled(!st.loading, row).changed() {
                                toggle = Some((id.clone(), on));
                            }
                        }
                    });
                ui.add_space(6.0);

                ui.horizontal_wrapped(|ui| {
                    for (label, hours) in PERIODS {
                        ui.selectable_value(&mut st.hours, *hours, *label);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    let ready = !st.running && !st.loading && !selected.is_empty();
                    if ui
                        .add_enabled(ready, egui::Button::new(format!("Tóm tắt {} nhóm", selected.len())))
                        .clicked()
                    {
                        start = Some(false);
                    }
                    if ui.add_enabled(ready, egui::Button::new("Đề xuất thư mục")).clicked() {
                        start = Some(true);
                    }
                    if st.running && ui.button("Dừng").clicked() {
                        stop = true;
                    }
                });
                if st.running {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(muted(st.progress.clone()));
                    });
                }
                if let Some(err) = &st.error {
                    ui.label(RichText::new(err).size(12.0).color(pal.text_primary));
                }
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("ai_digest_results")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if !st.suggestions.is_empty() {
                            ui.label(strong("Thư mục AI đề xuất"));
                            for (on, sug) in &mut st.suggestions {
                                let names: Vec<&str> = groups
                                    .iter()
                                    .filter(|(id, _)| sug.thread_ids.contains(id))
                                    .map(|(_, name)| name.as_str())
                                    .collect();
                                ui.checkbox(on, format!("{} ({} nhóm)", sug.name, names.len()));
                                ui.label(muted(names.join(", ")));
                            }
                            let any = st.suggestions.iter().any(|(on, _)| *on);
                            if ui.add_enabled(any, egui::Button::new("Áp dụng mục đã chọn")).clicked() {
                                apply = true;
                            }
                            ui.separator();
                        }
                        for r in st.results.iter().filter(|r| groups.iter().any(|(id, _)| *id == r.thread_id)) {
                            ui.push_id(&r.thread_id, |ui| {
                                ui.label(strong(&r.name));
                                match &r.result {
                                    Ok(text) => {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(text).size(12.5).color(pal.text_primary),
                                            )
                                            .wrap()
                                            .selectable(true),
                                        );
                                    }
                                    Err(e) => {
                                        ui.label(muted(format!("Không tóm tắt được: {e}")));
                                    }
                                }
                                ui.add_space(8.0);
                            });
                        }
                        if st.results.is_empty() && st.suggestions.is_empty() {
                            ui.label(muted("Tick các nhóm cần đọc rồi bấm Tóm tắt.".into()));
                        }
                    });
            });

        if let Some((id, on)) = toggle {
            self.set_ai_group_allowed(&id, on);
        }
        if let Some(folders) = start {
            self.start_ai_job(selected, folders);
        }
        if stop {
            self.ai_digest.stop_job();
        }
        if apply {
            self.apply_ai_folders();
        }
        if open_settings {
            self.ai_digest.close();
            self.settings_modal_open = true;
            self.settings_tab = SettingsTab::Utilities;
        }
        if !open {
            self.ai_digest.close();
        }
    }
}
