//! Routing, retention and admission for child results are selected by the recipient alone.
use super::LocalAgentControl;
use super::LocalAgentRuntime;
use crate::CodexThread;
use crate::agent::api::AgentTurnOutcome;
use crate::context::ContextualUserFragment;
use crate::context::SubagentNotification;
use crate::session::session::Session;
use codex_features::Feature;
use codex_protocol::ThreadId;
use codex_protocol::models::ContentItemMetadata;
use codex_protocol::models::ContentItemNamespace;
use codex_protocol::protocol::AgentStatus;
use codex_protocol::protocol::MultiAgentVersion;
use codex_protocol::protocol::SessionSource;
use codex_protocol::protocol::SubAgentSource;
use std::sync::Arc;

pub(super) fn resumes_parent(status: &AgentStatus) -> bool {
    matches!(status, AgentStatus::Completed(_) | AgentStatus::Errored(_))
}

impl LocalAgentControl {
    pub(super) async fn notify_legacy_parent(&self, outcome: AgentTurnOutcome) {
        let SessionSource::SubAgent(SubAgentSource::ThreadSpawn {
            parent_thread_id,
            agent_path,
            ..
        }) = &outcome.source
        else {
            return;
        };
        let Ok(state) = self.runtime.upgrade() else {
            return;
        };
        let Ok(parent) = state.get_thread(*parent_thread_id).await else {
            return;
        };
        let reference = agent_path
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| outcome.thread_id.to_string());
        parent
            .deliver_legacy_status(&reference, outcome.status)
            .await;
    }
}

impl LocalAgentRuntime {
    pub(crate) async fn reports_legacy_result(
        &self,
        version: MultiAgentVersion,
        source: &SessionSource,
    ) -> bool {
        version == MultiAgentVersion::V1
            && match source.parent_thread_id() {
                Some(parent) => self.parent_continues_subagent_results(parent).await,
                None => false,
            }
    }

    pub(crate) async fn retain_result_recipient(&self, source: &SessionSource) -> Option<Arc<()>> {
        if self
            .parent_continues_subagent_results(source.parent_thread_id()?)
            .await
        {
            self.completion_parent_guard(source)
        } else {
            None
        }
    }

    /// Whether a loaded parent runs with subagent continuation. The parent's flag selects how
    /// its children's results reach it and whether they keep it loaded.
    pub(crate) async fn parent_continues_subagent_results(
        &self,
        parent_thread_id: ThreadId,
    ) -> bool {
        let Ok(state) = self.upgrade() else {
            return false;
        };
        state
            .get_thread(parent_thread_id)
            .await
            .is_ok_and(|parent| parent.continues_subagent_results())
    }

    /// Keeps a spawned child's parent loaded until this child turn has reported its result.
    pub(crate) fn completion_parent_guard(
        &self,
        session_source: &SessionSource,
    ) -> Option<Arc<()>> {
        let SessionSource::SubAgent(SubAgentSource::ThreadSpawn {
            parent_thread_id, ..
        }) = session_source
        else {
            return None;
        };
        Some(self.residency.retain_completion_parent(*parent_thread_id))
    }

    pub(crate) fn has_outstanding_child_completion(&self, thread_id: ThreadId) -> bool {
        self.residency.has_outstanding_child_completion(thread_id)
    }
}

impl Session {
    fn continues_subagent_results(&self) -> bool {
        self.enabled(Feature::SubagentContinuation)
            && self.multi_agent_version() != Some(MultiAgentVersion::V3)
    }

    /// Stop leaves results queued until a user starts the next turn.
    pub(crate) async fn should_continue_for_subagent_results(&self) -> bool {
        self.continues_subagent_results()
            && !self.is_interrupted()
            && self.input_queue.has_pending_subagent_results().await
    }
}

impl CodexThread {
    pub(super) fn continues_subagent_results(&self) -> bool {
        self.session.continues_subagent_results()
    }

    pub(super) async fn deliver_legacy_status(&self, reference: &str, status: AgentStatus) {
        let config = self.config().await;
        let namespace = match self
            .multi_agent_version()
            .unwrap_or_else(|| config.multi_agent_version_from_features())
        {
            MultiAgentVersion::Disabled => None,
            MultiAgentVersion::V1 => Some(ContentItemNamespace::MultiAgentV1),
            MultiAgentVersion::V2 | MultiAgentVersion::V3 => Some(
                config
                    .multi_agent_v2
                    .tool_namespace
                    .clone()
                    .map(ContentItemNamespace::from)
                    .unwrap_or(ContentItemNamespace::Functions),
            ),
        };

        let continues = self.continues_subagent_results() && resumes_parent(&status);
        let item = ContextualUserFragment::into(
            SubagentNotification::new(reference, status)
                .with_metadata(ContentItemMetadata::tool(namespace)),
        );
        if continues {
            if !self.has_shutdown_status() {
                self.session
                    .input_queue
                    .enqueue_subagent_notification(item)
                    .await;
            }
        } else {
            self.session.inject_no_new_turn(vec![item], None).await;
        }
    }

    /// Whether child work or an unconsumed child result still needs this loaded runtime.
    ///
    /// This is independent of client subscriptions: a running child still reports here.
    /// Without subagent continuation nothing is retained, so idle unloading stays unchanged.
    pub async fn has_pending_subagent_work(&self) -> bool {
        if !self.continues_subagent_results() {
            return false;
        }
        self.session
            .services
            .local_agent_runtime
            .has_outstanding_child_completion(self.session.thread_id)
            || self
                .session
                .input_queue
                .has_pending_subagent_results()
                .await
            || self.session.active_turn.lock().await.is_some()
    }
}
