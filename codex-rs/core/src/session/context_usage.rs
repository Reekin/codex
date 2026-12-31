use super::context_window::context_window_token_status_for_state;
use super::session::Session;
use super::turn_context::TurnContext;
use crate::client_common::Prompt;
use crate::context_manager::context_usage::PriorReasoning;
use crate::context_manager::context_usage::RequestOverhead;
use crate::context_manager::context_usage::context_usage;
use crate::context_manager::context_usage::estimate_tools_tokens;
use crate::state::SessionState;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;

/// Tracks whether a sampled response's reported input measures the active context.
///
/// Server-side web search runs another model pass inside the same response, and each pass reads
/// the whole context again, so the provider reports the context several times over. Such usage
/// still counts toward totals, but the active context is the request's own active usage plus
/// what the response generated.
///
/// A cleanup, compaction or rollback that replaces history while the request is in flight makes
/// the response measure a context that no longer exists; its usage only counts toward totals.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResponseContext {
    pub(crate) input_item_count: usize,
    request_tokens: i64,
    /// History version the request was built from; unknown for usage outside sampling.
    history_version: Option<u64>,
    server_search: bool,
}

impl ResponseContext {
    pub(crate) fn from_history(history: &crate::context_manager::ContextManager) -> Self {
        Self {
            input_item_count: history.raw_items().len(),
            request_tokens: history.get_total_token_usage(),
            history_version: Some(history.history_version()),
            server_search: false,
        }
    }

    pub(crate) fn observe(&mut self, item: &ResponseItem) {
        self.server_search |= matches!(item, ResponseItem::WebSearchCall { .. });
    }

    /// Whether history was replaced after this request was sent.
    pub(crate) fn is_stale(&self, history_version: u64) -> bool {
        self.history_version
            .is_some_and(|version| version != history_version)
    }

    /// Usage that measures the active context after this response.
    pub(crate) fn active_usage(&self, usage: &TokenUsage) -> TokenUsage {
        if !self.server_search {
            return usage.clone();
        }
        let input_tokens = usage.input_tokens.min(self.request_tokens);
        TokenUsage {
            input_tokens,
            cached_input_tokens: usage.cached_input_tokens.min(input_tokens),
            cache_write_input_tokens: usage.cache_write_input_tokens.min(input_tokens),
            output_tokens: usage.output_tokens,
            reasoning_output_tokens: usage.reasoning_output_tokens,
            total_tokens: input_tokens.saturating_add(usage.output_tokens),
            codex_rollout_budget_units: None,
        }
    }
}

impl Session {
    /// Remembers the base-instruction and tool-definition size of the prompt being sampled.
    /// Windows that carry instructions and tools in history send them empty here.
    pub(crate) async fn record_request_overhead(&self, prompt: &Prompt) {
        let overhead = RequestOverhead::new(
            &prompt.base_instructions.text,
            estimate_tools_tokens(&prompt.tools),
        );
        self.state.lock().await.request_overhead = overhead;
    }
}

impl SessionState {
    /// Attaches the current active context usage to the latest token usage snapshot.
    pub(super) fn refresh_context_usage(&mut self, turn_context: &TurnContext) {
        let Some(mut info) = self.token_info() else {
            return;
        };
        let model = turn_context.capture_current_model_info();
        let status = context_window_token_status_for_state(
            self,
            &turn_context.config,
            Some(turn_context),
            &model,
        );
        let prior_reasoning = if model.retains_prior_reasoning {
            PriorReasoning::Retained
        } else {
            PriorReasoning::Dropped
        };
        let items: Vec<_> = self.history.raw_items().collect();
        info.context_usage = Some(context_usage(
            &items,
            &self.history.file_audio_durations,
            self.request_overhead,
            prior_reasoning,
            status.active_context_tokens,
            status.auto_compact_token_limit,
        ));
        self.set_token_info(Some(info));
    }
}
