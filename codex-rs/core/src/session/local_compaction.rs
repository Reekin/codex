//! Session hooks for local context compaction: marking state, private usage accounting and the
//! durable installation of a replacement view.

use std::sync::Arc;

use codex_history::CompactedItem;
use codex_history::ResponseItemEnvelope;
use codex_history::RolloutItem;
use codex_protocol::ThreadId;
use codex_protocol::error::CodexErr;
use codex_protocol::error::Result as CodexResult;
use codex_protocol::protocol::EventMsg;
use codex_protocol::protocol::TokenCountEvent;
use codex_protocol::protocol::TokenUsage;
use codex_protocol::protocol::TurnContextItem;
use codex_protocol::protocol::WorldStateItem;

use super::TokenUsageContext;
use super::session::Session;
use super::step_settings::ResolvedStepSettings;
use super::thread_settings;
use super::turn_context::TurnContext;
use crate::context::world_state::WorldStateSnapshot;
use crate::context_manager::estimate_item_token_count;
use crate::local_compaction::AnalysisKind;
use crate::local_compaction::LocalCompactionState;
use crate::state::AutoCompactWindowIds;
use crate::state::ReasoningEffortPin;

/// A replacement view and the conditions under which it may still be installed.
pub(crate) struct LocalInstall {
    /// History the replacement was computed from; it must still be a prefix of the live history.
    pub(crate) source: Vec<ResponseItemEnvelope>,
    pub(crate) user_revision: u64,
    /// Full window the replacement belongs to.
    pub(crate) generation: u64,
    pub(crate) replacement: Vec<ResponseItemEnvelope>,
    /// The fresh instruction baseline of a full compaction; tool cleanup keeps the current one.
    pub(crate) fresh_baseline: Option<(TurnContextItem, WorldStateSnapshot)>,
    pub(crate) message: String,
    pub(crate) compaction_response_id: Option<String>,
    pub(crate) max_history_tokens: usize,
}

impl Session {
    pub(crate) async fn local_compaction_state(&self) -> LocalCompactionState {
        self.state.lock().await.local_compaction.clone()
    }

    /// Stores the state of a cleanup cycle unless a full-window reset happened meanwhile.
    pub(crate) async fn set_local_compaction_state(&self, state: LocalCompactionState) {
        let mut current = self.state.lock().await;
        if current.local_compaction.generation == state.generation {
            current.local_compaction = state;
        }
    }

    /// Held across a cleanup cycle so automatic and manual cleanup cannot overwrite each other.
    pub(crate) async fn lock_local_compaction_boundary(&self) -> tokio::sync::OwnedMutexGuard<()> {
        let boundary = self.state.lock().await.local_compaction.boundary();
        boundary.lock_owned().await
    }

    /// The thread this one was forked from, whose validated tool marks it may inherit.
    pub(crate) async fn forked_from_thread_id(&self) -> Option<ThreadId> {
        self.state
            .lock()
            .await
            .session_configuration
            .forked_from_thread_id
    }

    /// Base-instruction and tool-definition size of the latest sampled prompt.
    pub(crate) async fn record_local_prompt_tokens(&self, prompt: &crate::Prompt) {
        let tools = codex_tools::create_tools_json_for_responses_api(&prompt.tools)
            .and_then(|tools| serde_json::to_vec(&tools))
            .map_or(0, |json| json.len().div_ceil(4));
        self.state.lock().await.local_prompt_tokens =
            codex_utils_output_truncation::approx_token_count(&prompt.base_instructions.text)
                + tools;
    }

    pub(crate) async fn local_prompt_tokens(&self) -> usize {
        self.state.lock().await.local_prompt_tokens
    }

    /// Out-of-turn cleanup reports against the running turn when there is one.
    pub(crate) async fn local_compaction_turn(self: &Arc<Self>) -> Arc<TurnContext> {
        match self.active_turn_context_and_cancellation_token().await {
            Some((turn, _)) => turn,
            None => self.new_default_turn().await,
        }
    }

    pub(crate) async fn cancel_local_compaction(&self) {
        let mut state = self.state.lock().await;
        state.local_compaction.reset_window();
        state.background_compaction_usage = None;
    }

    /// Remembers the originating turn's usage so a batch finishing in a later turn still adds
    /// to it. Returns false when the full window changed since the batch was packed.
    pub(crate) async fn begin_local_compaction_usage(
        &self,
        turn_id: &str,
        generation: u64,
    ) -> bool {
        let mut state = self.state.lock().await;
        if state.local_compaction.generation != generation {
            return false;
        }
        let usage = state
            .latest_token_usage_record
            .as_ref()
            .filter(|record| record.turn_id == turn_id)
            .map(|record| record.turn_token_usage.clone())
            .unwrap_or_default();
        state.background_compaction_usage = Some((turn_id.to_string(), usage));
        true
    }

    /// The hard limit of `model_info` under the turn's configuration, in provider tokens.
    pub(crate) async fn local_compaction_hard_limit(
        &self,
        turn: &TurnContext,
        model_info: &codex_protocol::openai_models::ModelInfo,
    ) -> usize {
        super::context_window::context_window_token_status_for_model(
            self,
            &turn.config,
            Some(turn),
            model_info,
        )
        .await
        .auto_compact_token_limit
        .and_then(|limit| usize::try_from(limit).ok())
        .unwrap_or(128_000)
    }

    /// Charges private inference to the thread's totals without changing foreground
    /// occupancy, the foreground turn's usage record or completion state.
    pub(crate) async fn record_local_compaction_usage(
        &self,
        turn: &TurnContext,
        settings: &ResolvedStepSettings,
        response_id: &str,
        usage: Option<&TokenUsage>,
        kind: AnalysisKind,
    ) -> CodexResult<()> {
        let Some(usage) = usage else {
            return Ok(());
        };
        let record = {
            let mut state = self.state.lock().await;
            let foreground = (kind == AnalysisKind::Background)
                .then(|| state.latest_token_usage_record.clone())
                .flatten();
            let record = state.record_token_usage(
                self.thread_id,
                turn,
                self.session_id(),
                response_id.to_string(),
                Some(&settings.model_info.slug),
                usage,
            );
            if let Some(mut foreground) = foreground {
                foreground.thread_token_usage = record.thread_token_usage.clone();
                if foreground.turn_id == record.turn_id {
                    foreground.turn_token_usage = record.turn_token_usage.clone();
                }
                state.latest_token_usage_record = Some(foreground);
            }
            if kind == AnalysisKind::Background {
                state.background_compaction_usage = None;
            }
            record
        };
        self.persist_rollout_items(&[RolloutItem::TokenUsageRecord(record)])
            .await;
        self.record_token_usage_info(
            turn,
            settings,
            crate::client_common::SamplingUsage {
                provider: Some(usage.clone()),
                charge: Default::default(),
            },
            TokenUsageContext::SpendingOnly,
        )
        .await
    }

    /// Reports the charged totals without recomputing the foreground snapshot; the request
    /// may belong to a model used in an earlier turn.
    pub(crate) async fn send_local_compaction_token_count(&self, turn: &TurnContext) {
        let (info, rate_limits) = self.state.lock().await.token_info_and_rate_limits();
        self.send_event(
            turn,
            EventMsg::TokenCount(TokenCountEvent { info, rate_limits }),
        )
        .await;
    }

    /// Persists the originals and a consistent checkpoint, then installs `install` as the live
    /// history. Returns false when the source changed or the result would not fit.
    pub(crate) async fn install_local_compaction(
        self: &Arc<Self>,
        install: LocalInstall,
    ) -> CodexResult<bool> {
        let session = Arc::clone(self);
        // Dropping the caller on cancellation leaves the persistence transaction running.
        // Its in-memory commit has no await after the successful durability barrier.
        tokio::spawn(async move {
            let _settings_guard = thread_settings::acquire_persistence_lock(&session).await;
            let settings_event = thread_settings::applied_event(&session).await;
            let mut state = session.state.lock().await;
            let LocalInstall {
                source,
                user_revision,
                generation,
                mut replacement,
                fresh_baseline,
                message,
                compaction_response_id,
                max_history_tokens,
            } = install;
            if state.local_compaction.generation != generation
                || state
                    .history
                    .conversation_history_snapshot()
                    .user_message_revision()
                    != user_revision
                || !state.history.annotated_items().starts_with(&source)
            {
                return Ok(false);
            }
            replacement.extend_from_slice(&state.history.annotated_items()[source.len()..]);
            let tokens = replacement.iter().fold(0_usize, |tokens, item| {
                tokens.saturating_add(
                    usize::try_from(estimate_item_token_count(&item.item)).unwrap_or(0),
                )
            });
            if tokens > max_history_tokens {
                return Ok(false);
            }
            for item in &mut replacement {
                session.assign_missing_response_item_id(&mut item.item);
            }
            let full = fresh_baseline.is_some();
            let (reference, baseline) = match fresh_baseline {
                Some((reference, mut baseline)) => {
                    if let Some(previous) = state.history.world_state_baseline() {
                        baseline.retain_input_context(previous);
                    }
                    (Some(reference), Some(baseline))
                }
                None => (
                    state.reference_context_item(),
                    state
                        .history
                        .world_state_checkpoint()
                        .map(|checkpoint| WorldStateSnapshot::from(&checkpoint.state)),
                ),
            };
            let mut history = state.history.clone();
            history.checkpoint_sampling(&mut replacement);
            let invalidate_reviews = history
                .replace_compacted(replacement.clone(), /*reviewer_compaction_hash*/ None);
            history.set_reference_context_item(reference.clone());
            if let Some(baseline) = baseline.as_ref() {
                history.set_world_state_baseline(baseline.clone());
            }
            let window_number = state.auto_compact_window_number().saturating_add(1);
            let current = state.auto_compact_window_ids();
            let window_ids = AutoCompactWindowIds {
                first_window_id: current.first_window_id.clone(),
                previous_window_id: Some(current.window_id.clone()),
                window_id: session.context_ids.next_window(),
            };
            let checkpoint = CompactedItem {
                message,
                replacement_history: Some(replacement),
                guardian_history: history.guardian_history_checkpoint(),
                retained_context: Some(history.retained_context().clone()),
                mcp_resource_origins: session.services.mcp_runtime.resource_origin_checkpoint(),
                window_number: Some(window_number),
                first_window_id: Some(window_ids.first_window_id.clone()),
                previous_window_id: window_ids.previous_window_id.clone(),
                window_id: Some(window_ids.window_id.clone()),
                compaction_response_id,
                latest_token_usage_record: state.latest_token_usage_record.clone(),
                resume_metadata: Some(session.compaction_resume_metadata(&state)),
            };
            let mut items = vec![RolloutItem::Compacted(Box::new(checkpoint))];
            if let Some(baseline) = baseline {
                items.push(RolloutItem::WorldState(WorldStateItem::full(
                    baseline.into_object(),
                )));
            }
            if let Some(reference) = reference {
                items.push(RolloutItem::TurnContext(reference));
            }
            items.push(RolloutItem::EventMsg(settings_event));
            if let Some(live_thread) = session.live_thread() {
                // Preserve originals before persisting the replacement. Use the fallible
                // writer directly so a failed append or flush cannot install a live-only view.
                live_thread.flush().await.map_err(std::io::Error::other)?;
                live_thread
                    .append_items(&items)
                    .await
                    .map_err(std::io::Error::other)?;
                live_thread.flush().await.map_err(std::io::Error::other)?;
            }
            state.install_local_compacted_history(
                history,
                invalidate_reviews,
                window_number,
                window_ids,
            );
            if full {
                state.reasoning_effort_pin = ReasoningEffortPin::UseFirstRequest;
            }
            state.queue_pending_session_start_source(codex_hooks::SessionStartSource::Compact);
            Ok::<_, CodexErr>(true)
        })
        .await?
    }
}
